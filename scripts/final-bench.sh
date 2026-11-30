#!/usr/bin/env bash
# Final real test on the merged build: golden parity, speculative-decoding gates, speed, pi agent on both APIs.
# Usage: scripts/final-bench.sh [golden] [spec] [speed] [pi]    (no arguments = all four, in that order)
# Output goes to $OUT (default target/final-bench/<timestamp>); every step logs there and the summary is summary.md.
# Model runs take the shared lock; run on an otherwise idle machine for clean speed numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export RUSTUP_HOME=$ROOT/.tmp-toolchain/rustup CARGO_HOME=$ROOT/.tmp-toolchain/cargo
export INKLING_NASM=$ROOT/.tmp-toolchain/nasm/bin/nasm
MODEL=${MODEL:-$HOME/Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf}
LES=${LES:-$HOME/Downloads/Inkling-2-Mini-UD-Q4_K_XL.les.gguf}
MMPROJ=${MMPROJ:-$HOME/Downloads/mmproj-BF16.gguf}
SCRATCH=${INKLING_SCRATCH:?set INKLING_SCRATCH to the directory holding the llama.cpp checkout and build}
LLAMA_BENCH=${LLAMA_BENCH:-$SCRATCH/llama.cpp/build/bin/llama-bench}
CACHE=${CACHE:-7}
LOCK=${INKLING_LOCK:-/tmp/inkling-model.lock}
OUT=${OUT:-$ROOT/target/final-bench/$(date +%Y%m%d-%H%M)}
MODES=(off ngram auto ngram-map-k ngram-map-k4v ngram-mod ngram-cache suffix)
INK=$ROOT/target/release/inkling
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=(golden spec speed pi)
mkdir -p "$OUT"; SUM=$OUT/summary.md
log() { echo "$*" | tee -a "$SUM"; }

rustup run stable cargo build --locked --release 2>&1 | tail -1
log "# Final bench $(date '+%F %H:%M'), $(git rev-parse --short HEAD), expert cache ${CACHE} GiB"

for step in "${steps[@]}"; do case $step in
golden)  # bit-identical logits vs llama.cpp on the 4 golden fixtures, plus tiled = serial prefill
  log "## golden"
  python3 -I scripts/golden.py compare --scratch "$SCRATCH" --artifacts "$OUT/golden" --check-prefill \
    >"$OUT/golden.log" 2>&1 && log "pass" || { log "FAIL (see golden.log)"; tail -5 "$OUT/golden.log"; }
  ;;
spec)    # greedy parity of every mode vs off: golden, 512-token workloads, both APIs, chat, sampling, rollback
  log "## spec gates"
  python3 -I scripts/spec-gates.py golden --model "$LES" --out "$OUT/spec" --modes "${MODES[@]}" \
    --build-static-cache >"$OUT/spec-golden.log" 2>&1 || { log "golden FAIL"; exit 1; }
  for gate in parity serve chat sampling controls boundary streamed; do
    python3 -I scripts/spec-gates.py "$gate" --model "$LES" --out "$OUT/spec" --modes "${MODES[@]}" \
      --static-cache "$OUT/spec/spec-static.json" >"$OUT/spec-$gate.log" 2>&1 \
      && log "$gate pass" || { log "$gate FAIL (see spec-$gate.log)"; break; }
  done
  ;;
speed)   # llama.cpp vs inkling pp64/tg32, then 512-token decode per workload and spec mode, two rounds
  log "## speed"
  for round in 1 2; do
    log "### round $round"
    flock "$LOCK" "$LLAMA_BENCH" -m "$MODEL" -t 8 -p 64 -n 32 -r 3 -o md 2>/dev/null | grep -E 'pp64|tg32' \
      | sed 's/^/llama.cpp /' | tee -a "$SUM"
    flock "$LOCK" "$INK" bench -m "$LES" -t 8 -p 64 -n 32 -r 3 --expert-cache-gib "$CACHE" 2>/dev/null \
      | grep -E '^\| (pp|tg)' | sed 's/^/inkling /' | tee -a "$SUM"
    python3 -I scripts/spec-gates.py decode --model "$LES" --out "$OUT/speed$round" --modes "${MODES[@]}" \
      --build-static-cache >"$OUT/speed$round.log" 2>&1 || log "decode round $round FAIL"
    for f in "$OUT/speed$round"/parity/*.log; do
      printf '%s %s\n' "$(basename "$f" .log)" "$(grep -m1 -E '^\| tg' "$f" | cut -d'|' -f3)"
    done | column -t | tee -a "$SUM"
  done
  ;;
pi)      # real pi coding-agent tasks on both APIs with --spec ngram
  log "## pi agent (--spec ngram)"
  P=$OUT/pi; mkdir -p "$P/agent" "$P/work-oai" "$P/work-ant"
  # pi providers for both server APIs; this isolated agent dir leaves the user's pi config alone.
  model='"models": [{"id": "inkling-2-mini", "contextWindow": 32768, "maxTokens": 4096, "reasoning": true, "input": ["text", "image"]}]'
  cat >"$P/agent/models.json" <<JSON
{"providers": {
  "inkling-oai": {"baseUrl": "http://127.0.0.1:8080/v1", "api": "openai-completions", "apiKey": "local", $model},
  "inkling-ant": {"baseUrl": "http://127.0.0.1:8080", "api": "anthropic-messages", "apiKey": "local", $model}
}}
JSON
  flock "$LOCK" "$INK" serve -m "$LES" --mmproj "$MMPROJ" --ctx 32768 --expert-cache-gib "$CACHE" -t 8 \
    --state-dir "$P/state" --max-tokens 4096 --spec ngram >"$P/server.log" 2>&1 &
  server=$!; trap 'kill $server 2>/dev/null' EXIT
  until curl -sf http://127.0.0.1:8080/health >/dev/null; do sleep 2; kill -0 $server || { log "server died"; exit 1; }; done
  export PI_CODING_AGENT_DIR=$P/agent PI_TELEMETRY=0
  task_oai='Write fib.py that prints the first 11 Fibonacci numbers on one line, run it with bash, and report the output.'
  task_ant='stats.py has a median() that is wrong for even-length lists. Fix it, make it raise ValueError on empty input, write test_stats.py with asserts and run it.'
  printf 'def median(xs):\n    xs = sorted(xs)\n    return xs[len(xs) // 2]\n' >"$P/work-ant/stats.py"
  for api in oai ant; do
    task_var=task_$api
    start=$SECONDS
    (cd "$P/work-$api" && timeout 1800 pi -p --provider "inkling-$api" --model inkling-2-mini --no-session \
       "${!task_var}" </dev/null >"$P/pi-$api.out" 2>&1) && r=done || r="exit $?"
    log "$api: $r in $((SECONDS - start)) s; files: $(ls "$P/work-$api" | tr '\n' ' ')"
  done
  (cd "$P/work-oai" && python3 fib.py 2>&1 | tee -a "$SUM") || log "fib.py failed"
  (cd "$P/work-ant" && python3 test_stats.py && log "test_stats.py pass") || log "test_stats.py FAIL"
  grep -E 'accepted' "$P/server.log" | tail -3 | tee -a "$SUM" || true
  kill $server; wait $server 2>/dev/null || true; trap - EXIT
  ;;
*) echo "unknown step $step" >&2; exit 2 ;;
esac; done
log "done: $OUT"
