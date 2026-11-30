# Testing

## Unit tests

```bash
cargo test --release --workspace
cargo test --release -p inkling-kernels vmath_exhaustive -- --ignored   # exp/tanh vs libm on all 2^32 inputs (~5 s)
```

The tests cover:
- every NASM kernel against its Rust oracle, including all tail lengths;
- the KV codecs against ggml's reference output (`crates/inkling-kv/tests/fixtures`, regenerated with
  `ggml.c` against the pinned llama.cpp build);
- the tokenizer and chat template against llama.cpp captures;
- the server end to end;
- the expert cache: eviction, leases, short and out-of-order reads;
- prefix-store corruption and eviction;
- speculative rollback and every drafter on hand-built token sequences.

Tests that need the model look for it in `$INKLING_MODEL_DIR` (default `~/Downloads`) and skip when it
is absent.

## Parity with llama.cpp

The reference is llama.cpp mainline at `db11654`, built as a CPU-only release
(`-DLLAMA_BUILD_UI=OFF`). Point `INKLING_SCRATCH` at a directory containing that checkout as
`llama.cpp/` with its `build/`.

```bash
python3 scripts/golden.py baseline --scratch "$INKLING_SCRATCH"                  # capture llama.cpp logits
python3 scripts/golden.py compare  --scratch "$INKLING_SCRATCH" --check-prefill  # compare the runtime
```

`golden.py` builds `scripts/llama-capture.cpp` as an `LD_PRELOAD` shim that records llama-completion's
logits and sampled IDs without changing its graph. `compare` then requires bit-identical logits on the
four fixtures in `tests/golden/forward.json` (`sequence`, `code`, `prose`, `chat`). With
`--check-prefill` it also requires tiled prefill to equal token-by-token decode.

## Gate and benchmark scripts

| Script | Checks |
|---|---|
| `scripts/final-bench.sh [golden] [spec] [speed] [pi]` | The full real test. Results go to `target/final-bench/<time>/summary.md` |
| `scripts/les-parity.sh` | LES streaming gives identical logits to the mmap path on the golden fixtures |
| `scripts/spec-gates.py <gate>` | Speculative decoding, each mode vs `off`. Gates: `golden`, `parity` (512-token workloads plus acceptance), `serve` (both APIs, JSON and SSE), `chat`, `sampling`, `controls`, `boundary`, `streamed` (SSD KV) |
| `scripts/bench-vs-llama.sh` | `llama-bench` vs `inkling bench` (mmap and LES at several expert budgets) |
| `scripts/kv-quality.py` | Perplexity of each KV codec vs llama.cpp |
| `scripts/kvl-matrix.py` | Long-context cells (T0/T1/T2, codecs, 16K–1M), two rounds in fresh processes |
| `scripts/prefix-reuse.py` | Three-turn chat through `serve`: identical output with and without prefix reuse, plus time to first token |
| `scripts/vision-gates.py` | Image encoder output and greedy text vs llama.cpp's `mtmd` (`scripts/mtmd-capture.cpp`) |
| `scripts/smoke-server.sh` | One curl request per server endpoint |

Model-running scripts take a shared lock file (`$INKLING_LOCK`, default `/tmp/inkling-model.lock`) so
two benchmarks never run at once. They also refuse to start while the machine is swapping. For clean
speed numbers, run them on an otherwise idle machine. Each benchmark runs two rounds and reports the
second.
