# How it works

This document follows one token through the runtime, then covers each subsystem: model binding, the
two engines, the kernels, expert streaming (LES), the KV cache and its long-context tiers, the prefix
store, speculative decoding, vision and the front ends.

## 1. The model

Inkling-2-Mini (`general.architecture = inkling2_loop`) stores 24 transformer layers but runs some of
them several times:

| Stored layers | Runs per token | Role |
|---|---|---|
| 0–5 | once | prelude |
| 6–17 | three times | looped core (`loop.start`, `loop.end`, `loop.count` in the GGUF) |
| 18–23 | once | coda |

That gives **48 layer visits per token**. Each visit has:
- **Attention:** 8 of the 48 visits use global attention (stored layers 5, 11, 17 and 23); the other
  40 use a 1,024-token sliding window.
  - Positions use a learned relative bias for distances below 1,024, not RoPE, plus a per-head attention sink.
  - Short causal convolutions run on K, V and the attention and FFN outputs.
  - The attention output is gated.
- **MoE FFN:** 128 experts, top-8, routed by a sigmoid router.
  - The router's bias affects only which experts are selected; route scale is 8.
  - Gate and up projections are fused, with the SiTU activation: tanh-softcapped gate × sigmoid gate × softcapped up.
- **Depth mixing (`attn_res`):** each block's input is a learned mixture of earlier block outputs.
- **Loop control:** between core passes, a message query plus tanh gain and forget gates decide how much
  of the previous pass carries over: `x ← (x − tanh(f)·x) + tanh(g)·m`.

The output head covers 200,058 used vocabulary rows, and logits are softcapped at 30. In the Unsloth
Q4_K_XL file, experts are NVFP4 in layers 0–19 and Q8_0 in layers 20–23, with the rest Q8_0, BF16 or F32.

**Weight binding** (`inkling-engine/src/weights.rs`): the 48 visits are bound to the 24 stored layers
from the GGUF metadata alone. We call this the native GGUF graft. No converted copy of the model is
needed, and a GGUF with a different loop range or count binds the same way.

## 2. Two engines

- **Reference engine** (`engine/src/reference`): a scalar, readable implementation of the graph. It is
  the oracle for every optimisation and is selected with `--reference`.
- **Fast engine** (`engine/src/fast`): tiled, causal and multi-threaded, over the same weights.
  - **Prefill:** runs prompt tokens as tiles of up to 64 rows. With `--prefill-chunk N` it goes
    layer-major instead: N tokens pass through one visit before the next visit starts, so each expert
    is read about once per chunk.
  - **Decode:** runs one token, or a verification tile during speculative decoding.

**Numerics.** In the default `--math ggml` mode, activations are quantized and reduced exactly as
llama.cpp's CPU backend does it: Q8 activation rounding, butterfly reduction order, F16 KV rounding,
and libm `expf`/`tanhf` results. Logits are therefore **bit-identical to llama.cpp** on the golden
fixtures. Tiled prefill is bit-identical to token-by-token decode, which is what makes speculative
verification exact. Every faster kernel has to meet the same bar: bit-exact against the Rust oracle
before it is kept.

**Thread pool** (`engine/src/pool.rs`): one worker per core with static row partitions. Workers spin
briefly between jobs, then park.

## 3. Kernels

Rust with AVX-512 intrinsics, plus NASM in `crates/*/asm/`:

| Kernel | Where | Notes |
|---|---|---|
| Q8_0 and NVFP4 GEMV (decode) | `kernels/asm/quant.asm` | VNNI integer dot products. At memory bandwidth, about 86% of decode time |
| Grouped GEMM for expert tiles (prefill) | `quant.asm` | One weight read serves every token routed to that expert |
| F32 projections | `kernels/asm/f32.asm` | Router, loop controls; four rows share each activation load |
| `expf`, `tanhf` | `kernels/asm/vmath.asm` | Eight lanes in double precision with glibc 2.44's exact algorithm (exp2f table with FMA for `expf`, CORE-MATH rational for `tanhf`). Bit-identical to scalar libm on **all 2^32 inputs**; 3.4–3.8× faster |
| KV page attention and encode | `kv/asm/pages.asm` | F16, Q8_0, Q4_0, FP8 E4M3, INT4. Three query heads per KV head, online softmax, values kept in registers |

On Zen 4, 256-bit (YMM) variants sometimes beat 512-bit ones; each kernel keeps whichever width
measured faster.

## 4. LES: experts from the SSD

The MoE experts are most of the model's bytes, but each token uses only 8 of 128 experts per visit.

**Packed file** (`les-shred`): every expert of a layer is rewritten as one 4 KiB-aligned extent (fused
gate/up, then down, padded) inside an I8 carrier tensor `blk.L.moe_exps_packed.weight`.
- Metadata follows OpenBMB llama.cpp-omni's Lookahead Expert Scheduling envelope (`les.moe.*`), with the
  capability `moe.inkling2_fused_gu_padded_v1`. Engines that don't know this layout reject the file
  instead of misreading it.
- Optional `les.hints.expert_usage` stores routing counts.
- `les-shred verify` checks every byte against the source.

**Expert cache** (`inkling-les`):
- **Reader:** io_uring with O_DIRECT, so reads skip the page cache. Each in-flight read has its own
  aligned buffer.
- **Slot cache:** byte-bounded, split across size classes (NVFP4 and Q8_0 experts) in proportion to
  their total bytes, so every layer keeps a similar fraction of its experts resident.
- **Eviction:** decayed-use (CRF) with a half-life in tokens. Requests for the same expert share one
  read, and experts in use are protected by reference counts.
- **Priorities:** demand reads first, then KV extents for the next global visit, then speculative
  expert reads (with a quota), then warm fill.
- **Warm fill:** at startup, free slots fill from the usage hints. Warm fill never evicts anything.
- **`--expert-cache-gib auto`:** uses what the machine can spare, leaving 2.5 GiB. On a 14 GiB machine
  that is about 7 GiB, giving roughly a 96% hit rate in decode.
- **`--prefetch`:** reads up to two predicted experts of the next visit during decode.

## 5. KV cache

Each visit has its own cache: a 1,024-row ring for sliding-window visits, a growing store for global
visits. K and V types are independent (`--cache-type-k/v`).
- **Codecs:** all llama.cpp types (`f32 f16 bf16 q8_0 q5_0 q5_1 q4_0 q4_1 iq4_nl`) plus
  `f8_e4m3`, `f8_e5m2` and `int4`. Integer types store with ggml's reference quantization, and the query
  side uses ggml's x86 Q8 rounding, so quantized KV also matches llama.cpp.
- **Pages:** rows are packed into 64-row pages; the attention kernels decode them in registers.

### Long-context tiers

Global attention grows with context and dominates beyond a few thousand tokens. Three tiers share one
attention implementation:

- **T0, resident:** everything in RAM. The default.
- **T1, exact streaming** (`--kv-stream-dir`):
  - Global KV is sealed into immutable 256-row extents on the SSD. Each extent is 4 KiB-aligned, with
    K and V of the same rows together.
  - `--kv-resident-rows` (default 2,048) stay pinned per slot. The newest partial page stays in RAM.
  - Because the visit order is fixed, a planner reads the next global visit's extents during the
    sliding-window visits in between. Reads go through the same I/O scheduler as the experts.
  - T1 output is **bit-identical** to T0 for F16, Q8_0, Q4_0 and INT4.
- **T2, sparse** (`--kv-sparse`), approximate:
  - Per 64-row group, the per-channel min/max of the keys (Quest bounds) gives an upper bound on each
    group's attention score.
  - Decode reads only the highest-bound groups, within `--kv-sparse-mib` per global visit.
  - It always includes the attention-sink page, the last 2,048 rows and the relative-bias window.
  - A reuse buffer (`--kv-reuse-mib`) keeps recently read groups.
  - With `--spec`, each row of a verification tile runs the same selection as single-token decode at
    that position. Each row then attends to its old groups (read up to the tile start) and to its
    recent rows, including the tile's own staged rows. Committed rows also enter the Quest bounds.
    Every verified row is therefore bit-identical to sparse decode, and speculation stays lossless
    with respect to `--kv-sparse`.
  - Gate: at least 95% teacher-forced greedy agreement and unchanged needle/passkey results.

| 16K context, F16 KV, 4 GiB expert cache | Decode | KV read per token |
|---|---|---|
| T0 | 4.57 tok/s | — |
| T1 | 3.96 tok/s | 448 MiB |
| T2 | 5.13 tok/s | 8 MiB |

Contexts of 128K–1M are tested with replicated real extents (`kv-bench --replay`).

## 6. Prefix store (`inkling-state`)

With `--state-dir`, `chat` and `serve` save conversations to the SSD and resume them.
- **Blocks:** global KV is stored in 256-row blocks keyed vLLM-style:
  `hash(parent key, model fingerprint, codec pair, block token IDs)`. Identical prefixes are found by
  walking the chain.
- **Checkpoints:** sliding-window rings, convolution state and position are saved every 4K rows and at
  each turn end, following SGLang HiCache's hybrid rule. Restore loads the deepest matching checkpoint
  and re-feeds only the remaining tokens. **Restore is bit-identical to recomputing.**
- **Integrity:** every section carries a checksum; a corrupt block removes itself and all its descendants.
- **Separation:** exact-produced and sparse-produced KV live in separate namespaces.
- **Limits:** `--state-gib` (LRU) and `--state-ttl-hours` bound the store.

Restore time to first token: 1.25 s at 16K, 2.15 s at 32K.

## 7. Speculative decoding

Decode is bound by memory bandwidth: every token reads about 3.8 GB of weights. Checking k drafted
tokens in one tile reads the weights once for all of them.

1. A drafter (`--spec`, see USAGE) proposes up to `--spec-k` tokens from the token history. No model
   runs for this.
2. The fast engine runs the drafts as one causal tile and gets k + 1 logit rows.
3. The longest prefix that the target agrees with is accepted:
   - **Greedy:** accept while the draft equals the argmax.
   - **Sampling:** standard speculative rejection sampling (accept a draft d with probability p(d),
     otherwise resample from the residual), so the output distribution is unchanged.
4. Rejected rows are rolled back exactly: global KV, sliding-window rings, all 48 convolution
   histories, position, and the LES/KV-L extents. The prefix store never sees rejected rows.

Draft length adapts to the running acceptance rate. On code, `ngram` gives +30–38%; on chat, where
replies rarely repeat earlier text, it is neutral. The default is `off`.

## 8. Vision (`inkling-vision`)

`--mmproj mmproj-BF16.gguf` loads the Inkling2V encoder.
1. Images are decoded (PNG, JPEG, data URIs) and resized to patches.
2. The encoder runs with AVX-512 BF16 dot products in `ggml` math mode.
3. The projected rows enter the prompt as embedding rows that bypass the token lookup.

Several images per request work on both APIs.

## 9. Front ends (`inkling-app`)

| Part | File | What it does |
|---|---|---|
| Tokenizer | `tokenizer.rs` | Matches llama.cpp's token IDs (golden test) |
| Template | `template.rs` | Rust reproduction of the GGUF's Jinja chat template, swappable through the `ChatTemplate` trait. Only template markup can produce control tokens |
| Parser | `parser.rs` | Incremental: splits model output into text, reasoning and tool calls while streaming |
| Sampler | `sampler.rs` | llama.cpp order: penalties, top-k, top-p, min-p, temperature; model defaults from `general.sampling.*` |
| Engine adapter | `engine.rs` | Prompt reuse, prefix-store hooks, context limits |
| Server | `server/` | One generation at a time with a bounded queue (`-np 1`); OpenAI and Anthropic request/response and SSE mapping |
| Parallel slots | `server/mod.rs`, `cli.rs`, `engine.rs` | `-np N`: one leaked model, N sessions each built in its own thread. A FIFO ticket lock around every engine call interleaves their forward passes. A dispatcher picks the idle slot with the longest common token prefix, then the least recently used |
| Speculative decoding | `spec.rs`, `spec/draft.rs` | Drafters and the shared lossless generation loop |
