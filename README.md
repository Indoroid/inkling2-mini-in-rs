# inkling2-mini-in-rs

A CPU inference runtime for **Inkling-2-Mini** (`inkling2_loop`, 24 stored layers, 48 layer visits per
token, 128-expert MoE) written in Rust with hand-written x86-64 NASM kernels. It is tuned for one
machine class: AMD Zen 4 with AVX-512 (VNNI, BF16, VBMI), 8 cores, ~14 GiB of RAM and a fast NVMe SSD.
The model's experts stream from the SSD, so the full model runs in far less RAM than its weight size.

It reads the Unsloth GGUF (`Inkling-2-Mini-UD-Q4_K_XL.gguf`) and its vision projector
(`mmproj-BF16.gguf`) directly. Weights are not included in this repository.

## What it does

- **Bit-exact with llama.cpp.** The default `ggml` math mode reproduces llama.cpp's CPU operand
  rounding and reduction order, so logits are bit-identical to llama.cpp on the golden fixtures.
- **Expert streaming (LES).** `les-shred` repacks the GGUF so every expert is one 4 KiB-aligned
  extent. An io_uring + O_DIRECT expert cache keeps the hot experts in RAM and reads the rest on demand.
- **Quantized KV cache** in every llama.cpp type plus FP8 and INT4, with NASM page kernels.
- **Long context.** Exact SSD-streamed KV (T1), Quest-style sparse KV (T2), and an SSD prefix store
  that restores earlier conversations without recomputing them.
- **Lossless speculative decoding** with seven n-gram drafters (`--spec`). Output is unchanged. It
  also works with sparse KV: the output then matches `--kv-sparse` without `--spec`.
- **Chat CLI, tool calls, reasoning effort, images**, and an **OpenAI- and Anthropic-compatible
  HTTP server** with streaming. Works with coding agents such as `pi`. `chat` labels the model's
  reasoning (`thinking:`) apart from its reply (`answer:`).
- **Parallel server slots** (`serve -np N`): N conversations share one loaded model and expert cache,
  each with its own SSD-backed KV, and stream at the same time.

## Performance (Ryzen 7 7840HS, 8 threads)

| Test | llama.cpp (mmap) | this runtime |
|---|---|---|
| Prompt, 64 tokens | 15.5 tok/s | 35.4 tok/s (before the assembly port) |
| Generation, 32 tokens | 5.56 tok/s | 9.31 tok/s |
| Prompt, 2,048 tokens | — | 35.0 tok/s (after the assembly port, was 26.7) |

Generation uses the LES file with the `auto` expert cache (about 7 GiB, 96% hit rate). With
`--spec ngram`, code generation runs about 30–38% faster again. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for where the time goes.

## Quick start

Requirements: Linux x86-64 with AVX-512 (the build targets `znver4`), Rust stable, NASM ≥ 2.16.
The build uses `$INKLING_NASM`, else `.tmp-toolchain/nasm/bin/nasm`, else `nasm` from `PATH`.

```bash
cargo build --release

# One-time: repack the GGUF for expert streaming (keeps the original).
./target/release/les-shred pack Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-Q4_K_XL.les.gguf
./target/release/les-shred verify Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-Q4_K_XL.les.gguf

M=Inkling-2-Mini-UD-Q4_K_XL.les.gguf
./target/release/inkling run  -m $M --prompt "Write a haiku about SSDs."
./target/release/inkling chat -m $M --mmproj mmproj-BF16.gguf --effort medium --spec ngram
./target/release/inkling serve -m $M --mmproj mmproj-BF16.gguf --ctx 32768 --state-dir ~/.cache/inkling --spec ngram

# Two parallel slots for agents, KV on the SSD (needs --kv-stream-dir, no --mmproj)
./target/release/inkling serve -m $M --ctx 256000 --state-dir ~/.cache/inkling \
  --kv-stream-dir ~/.cache/inkling/kv --spec ngram --prefetch -np 2
```

The server listens on `127.0.0.1:8080` and serves `/v1/chat/completions`, `/v1/completions`,
`/v1/messages` and `/v1/messages/count_tokens`.

## Documentation

- [docs/USAGE.md](docs/USAGE.md): every command and option, chat commands, the HTTP APIs, tools and
  reasoning effort, and agent setup.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works: the model graph, the two engines, the
  kernels, LES expert streaming, the KV cache and its tiers, the prefix store, speculative decoding
  and vision.
- [docs/TESTING.md](docs/TESTING.md): unit tests, llama.cpp parity, and the benchmark scripts.
- [Limitations](docs/USAGE.md#limitations): what each mode does not do, and the trade-offs between modes.

## Repository layout

| Path | Contents |
|---|---|
| `crates/inkling-gguf` | GGUF reader and the `les-shred` repacker |
| `crates/inkling-kernels` | Quantized GEMV/GEMM, activations and vector math (Rust + NASM in `asm/`) |
| `crates/inkling-engine` | Weight binding, the scalar reference engine, the fast tiled engine, thread pool |
| `crates/inkling-les` | Expert-streaming layout, io_uring reader and expert slot cache |
| `crates/inkling-kv` | KV codecs, pages, attention kernels (NASM in `asm/`), Quest bounds |
| `crates/inkling-state` | SSD prefix store (KV blocks and engine checkpoints) |
| `crates/inkling-vision` | Inkling2V image encoder for the BF16 projector |
| `crates/inkling-trace` | Expert routing traces, cache simulation, usage hints |
| `crates/inkling-app` | The `inkling` binary: tokenizer, template, sampler, tool parser, spec, chat, server, benches |
| `scripts/` | Parity, benchmark and gate scripts (see docs/TESTING.md) |
| `tests/golden` | Fixtures captured from llama.cpp |

## Credits

The n-gram drafters port ideas from llama.cpp's `common/ngram-*` and `speculative` code (MIT).
The LES envelope follows OpenBMB llama.cpp-omni's Lookahead Expert Scheduling metadata. Sparse KV
selection follows Quest. Golden fixtures come from llama.cpp mainline `db11654`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
