# Usage

All commands are subcommands of `inkling`. `-m/--model` takes the original GGUF or the LES-packed one;
the packed file is recommended. Most commands also read `INKLING_MODEL` and default to
`~/Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf`.

| Command | Purpose |
|---|---|
| `inspect <gguf>` | Print GGUF metadata and tensor offsets |
| `run` | Generate from a raw prompt, or from a templated user message with an optional image |
| `chat` | Interactive chat |
| `serve` | OpenAI- and Anthropic-compatible HTTP server |
| `bench` | Prompt-processing and generation speed, llama-bench style |
| `kv-bench` | Long-context decode with real or replayed KV state |
| `perplexity` | Perplexity over independent chunks, scored like `llama-perplexity` |
| `tokenize` | Print token IDs for text |
| `spec-cache build` | Build a static n-gram cache file for `--spec ngram-cache` |

Separate binaries: `les-shred` (repack and verify the GGUF), and `collect` / `sim` from
`inkling-trace` (routing traces and expert-usage hints).

## Preparing the model

```bash
les-shred pack   model.gguf model.les.gguf [--hints expert-usage.f32]
les-shred verify model.gguf model.les.gguf
les-shred inspect model.les.gguf
```

`pack` only moves bytes: each expert of a layer becomes one 4 KiB-aligned extent, and the resident
tensors (attention, router, norms, embeddings, output head) stay as they were. `--hints` embeds
per-expert usage counts (`les.hints.expert_usage`, F32 [128 experts × 24 layers]) that the expert
cache uses to warm itself at startup. To make a hints file, record routing traces with `collect`
on some prompts and run `sim --usage expert-usage.f32` on them.

## Options shared by run, chat, serve, bench and perplexity

**Threads and memory**

| Option | Default | Meaning |
|---|---|---|
| `-t, --threads` | 8 | Worker threads (one per physical core works best) |
| `--expert-cache-gib <GiB\|auto>` | `auto` for LES files | Expert cache size. `auto` = MemAvailable − trunk − KV − 2.5 GiB reserve. Unpacked files read experts through mmap unless a size is given |
| `--prefetch` | off | During decode, read up to 2 predicted experts of the next visit ahead of time |
| `--prefill-chunk <N>` | off | Layer-major prefill: N prompt tokens (multiple of 64, ≤ 8192) go through each visit before the next. 2048 is a good value for long prompts |

**KV cache**

| Option | Default | Meaning |
|---|---|---|
| `--cache-type-k`, `--cache-type-v` | `f16` | `f32 f16 bf16 f8_e4m3 f8_e5m2 q8_0 q5_0 q5_1 q4_0 q4_1 iq4_nl int4`; K and V may differ |
| `--kv-stream-dir <dir>` | off | T1: stream exact global-attention KV extents from this SSD directory |
| `--kv-resident-rows <N>` | 2048 | With streaming: global KV rows kept in RAM per slot (rounded down to 256) |
| `--kv-sparse` | off | T2: during decode, attend only to old KV groups selected by Quest bounds (approximate). Needs `--kv-stream-dir`. Works with `--spec`; turns off prefix reuse |
| `--kv-sparse-mib <MiB>` | 4 | T2 read budget per global visit |
| `--kv-reuse-mib <MiB>` | 128 | T2 cache of recently read groups |

**Sampling** (llama.cpp order: penalties, top-k, top-p, min-p, temperature)

`--temp` (≤ 0 is greedy), `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`,
`--frequency-penalty`, `--seed`. Unset values take the model's own defaults from `general.sampling.*`.

**Speculative decoding**

| Option | Default | Meaning |
|---|---|---|
| `--spec <mode>` | `off` | Drafter; see the table below |
| `--spec-k <N>` | 4 | Maximum draft length per verification batch (plus the sampled token, ≤ 64) |
| `--spec-cache-static <file>` | none | Static cache for `ngram-cache`, built with `inkling spec-cache build` |

| Mode | Drafts from |
|---|---|
| `ngram` | The longest suffix match (3, 2 or 1 tokens) earlier in the context. Measured +30–38% on code, +19% on agent traffic, about 0% on chat |
| `auto` | `ngram`, pausing when the running acceptance rate drops and probing again later |
| `ngram-map-k` | A map from the last three tokens to the continuation seen after them |
| `ngram-map-k4v` | Up to four continuations per key; proposes the most frequent |
| `ngram-mod` | A rolling-hash pool shared across requests in `serve` (bounded, LRU) |
| `ngram-cache` | llama.cpp lookup-style context + dynamic cache, kept across turns and requests, plus an optional static file |
| `suffix` | SuffixDecoding-style longest suffix over the prompt and earlier outputs |

Every mode is lossless: the full model verifies each drafted token, so greedy output is identical to
`--spec off` and sampled output has the same distribution. A poor drafter only costs speed.

With `--kv-sparse`, each drafted token is verified against the same sparse KV groups that
single-token sparse decode would select at that position. Greedy output is therefore identical to
`--kv-sparse` without `--spec`. It is not identical to exact KV, because sparse KV is approximate.

**Other**

`--mmproj <gguf>` enables images. `--math ggml|f32` (default `ggml`): `ggml` reproduces llama.cpp
bit for bit, `f32` keeps full-width activations. `--reference` runs the slow scalar oracle engine.

## run

```bash
inkling run -m model.les.gguf --prompt "Explain io_uring in two sentences." -n 256
inkling run -m model.les.gguf --mmproj mmproj-BF16.gguf --image photo.jpg --prompt "What is in this picture?"
inkling run -m model.les.gguf --raw --prompt "<raw text, no chat template>"
```

`--predict/-n` sets the number of tokens. Without `--raw` the prompt is wrapped in the chat template as
a user message.

## chat

```bash
inkling chat -m model.les.gguf --system "You are terse." --effort low --ctx 32768 --state-dir ~/.cache/inkling
```

Options: `--system`, `--effort`, `--tools <file.json>` (tool declarations), `--ctx`, `--max-tokens`,
`--state-dir/--state-gib/--state-ttl-hours` (prefix store, see below).

In-chat commands: `/system <text>`, `/effort <level>`, `/tools <file.json>`, `/think on|off`,
`/image <path>`, `/reset`, `/exit` or `/quit`. A trailing backslash continues the input on the next line.

**Reasoning display.** With `/think on` (the default), the model's reasoning prints dimmed under a
`thinking:` header. The reply follows under an `answer:` header; a tool call follows on a new line instead.
`/think off` hides the reasoning. In both modes the reasoning is kept in the conversation as
`reasoning_content`, separate from the reply.

**Reasoning effort** (`--effort`, `/effort`, or `reasoning_effort` in the APIs): `none`, `minimal`,
`low`, `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99]. It sets how much the model thinks
before answering.

## serve

```bash
inkling serve -m model.les.gguf --mmproj mmproj-BF16.gguf --ctx 32768 \
  --state-dir ~/.cache/inkling --spec ngram --host 127.0.0.1 --port 8080
```

| Option | Default | Meaning |
|---|---|---|
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--ctx` | 8192 | Maximum tokens (text plus image rows) per conversation, including generation |
| `--max-tokens` | 4096 | Per-request generation limit, and the OpenAI default |
| `--queue` | 8 | Requests that may wait behind the running one before the server answers 503 |
| `--state-dir`, `--state-gib`, `--state-ttl-hours` | off, 8, 168 | SSD prefix store: repeated prompt prefixes are restored instead of recomputed |
| `-np`, `--np`, `--parallel <N>` | 1 | Parallel slots, 1–8. N > 1 needs `--kv-stream-dir` and does not support `--mmproj` |

Endpoints:

| Route | API |
|---|---|
| `GET /health` | Liveness |
| `GET /v1/models` | OpenAI model list |
| `POST /v1/chat/completions` | OpenAI chat: messages, tools and `tool_choice`, images as `image_url` (data URIs), `reasoning_effort` (reasoning returned as `reasoning_content`), `stream` with SSE, `stream_options.include_usage` |
| `POST /v1/completions` | OpenAI text completion |
| `POST /v1/messages` | Anthropic Messages: system, tools, `tool_use`/`tool_result`, base64 image blocks, `thinking`, streaming events |
| `POST /v1/messages/count_tokens` | Anthropic token count |

By default (`-np 1`) the server runs one generation at a time and queues the rest. With `--state-dir`,
a request that starts with an earlier conversation reloads that prefix from the SSD, so multi-turn
agents only pay for the new tokens.

**Parallel slots (`-np N`, like llama-server).**
- One process loads the model and the expert cache once. It holds N independent sessions (slots).
- Each slot has its own KV on the SSD with the full `--ctx`. The expert cache is sized for N slots'
  resident KV, so it is smaller than with one slot.
- A new request goes to the idle slot whose last conversation shares the longest token prefix with
  it, then to the least recently used slot. Each agent conversation thus returns to the slot that
  already holds its KV.
- When all slots are busy, requests wait in the `--queue`.
- Slots take turns, one forward pass at a time, so concurrent requests stream together. This is not
  batched decoding: total tokens per second stays about the same as one slot; each stream gets a share.
- All slots share one `--state-dir`.

### Coding agents (pi example)

A `pi` `models.json` with both APIs on one server:

```json
{"providers": {
  "inkling-oai": {"baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions", "apiKey": "local",
                  "models": [{"id": "inkling-2-mini", "contextWindow": 32768, "maxTokens": 4096, "reasoning": true, "input": ["text", "image"]}]},
  "inkling-ant": {"baseUrl": "http://127.0.0.1:8080", "api": "anthropic-messages", "apiKey": "local",
                  "models": [{"id": "inkling-2-mini", "contextWindow": 32768, "maxTokens": 4096, "reasoning": true, "input": ["text", "image"]}]}
}}
```

Run `pi -p ... </dev/null` in scripts: `pi -p` waits for end of input on a non-terminal stdin.

For agents, prefer exact KV (no `--kv-sparse`) with `--spec ngram` and `--state-dir`. Agents resend
the whole conversation each turn, so prefix reuse matters most, and sparse KV turns it off. Add
`-np 2` (with `--kv-stream-dir`) when an agent runs subagents or you run two agents at once.

## Tool calls and the template

The chat template is rendered by Rust code (`crates/inkling-app/src/template.rs`) that reproduces the
GGUF's Jinja template exactly; `tests/golden/chat_template.jinja` and the template tests check it.
Content from messages, tool results and schemas can never produce control tokens: only template markup
can. A different template plugs in through the `ChatTemplate` trait.

The model writes `<|message_model|>NAME<|content_KIND|>BODY<|end_message|>` sections. The incremental
parser (`parser.rs`) turns them into text, reasoning and tool calls while streaming, reports malformed
sections without stopping, and flags a tool call cut off by the token limit.

## bench, kv-bench, perplexity

```bash
inkling bench -m model.les.gguf -p 512 -n 64 -r 2 -t 8 --expert-cache-gib 7
inkling bench -m model.les.gguf --workload prompt.txt --spec ngram -n 512     # one workload, spec stats
inkling kv-bench -m model.les.gguf --context 131072 -n 64 --text corpus.txt --data /ssd/kv-bench --replay --kv-stream-dir /ssd/kv
inkling perplexity -m model.les.gguf --file wiki.txt --context 512 --chunks 32
```

`bench` prints a llama-bench style table plus major faults, disk MB, expert hit rate and expert wait
time per token. `kv-bench` measures decode at long contexts. It prefills `--text` for real, or with
`--replay` fills the history from three real seed prefixes written as distinct extents (how 128K–1M
contexts are tested); `--prepared-dir` reuses prepared histories across runs.

## Limitations

**Hardware and model**
- x86-64 with AVX-512 only. The build targets `znver4` and needs NASM. Other CPUs are not supported.
- Only Inkling-2-Mini (`inkling2_loop`) GGUFs are supported.

**Sparse KV (`--kv-sparse`)**
- Approximate. Output differs from exact KV; the quality gate is at least 95% teacher-forced greedy
  agreement.
- Needs `--kv-stream-dir`.
- Turns off prefix reuse (`--state-dir` is accepted but unused), so every request recomputes its
  whole prompt. Sparse KV state is never reused as exact state.
- With `--spec`, greedy output equals `--kv-sparse` without `--spec`, not exact KV. The speedup is
  smaller than with exact KV: each verified row attends on its own, so only the weight and expert
  reads are shared. Measured: 45% of drafts accepted, decode 5.22 → 5.38 tok/s, on a 5K-token prompt.
- Tested on the real model up to about 5K tokens with `--spec`; longer contexts are covered only by
  unit tests and `kv-bench`.

**Speculative decoding (`--spec`)**
- Needs the fast engine. Not available with `--reference` or `--math f32`.
- Gains depend on repetition in the output: +30–38% on code, about 0% on free-form chat.

**Parallel slots (`serve -np N`)**
- N > 1 needs `--kv-stream-dir`. Without it the server refuses to start.
- N > 1 does not support `--mmproj` (images).
- Slots take turns per forward pass. Total throughput is about that of one slot, and each stream gets
  a share. It is not batched decoding.
- One forward pass is not split. A long prompt prefill on one slot pauses token output on the others
  until it finishes.
- Each slot holds its own resident KV in RAM, so the expert cache shrinks as N grows. Expect slower
  decode per token at high N on a 16 GiB machine.
- With `--kv-sparse`, slot choice gives no reuse, because prefix reuse is off.
- Slots share one `--state-dir`. When two slots touch the store at the same moment, one sees a miss
  and recomputes; output is unaffected.
- N is limited to 8.

**Chat**
- The `thinking:` and `answer:` labels are display only. Saved conversations and the server APIs are
  unchanged; the server returns reasoning as `reasoning_content` or Anthropic `thinking` blocks.
