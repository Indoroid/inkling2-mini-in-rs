#!/usr/bin/env bash
# Speed check: llama-bench vs inkling bench (mmap and LES configurations), -t 8 -p 64 -n 32 -r 3.
# Usage: scripts/bench-vs-llama.sh <llama-bench> <inkling> <model.gguf> <packed.les.gguf> [rounds]
# Run on an idle machine; report the last round.
set -euo pipefail
llama=$1 inkling=$2 model=$3 packed=$4 rounds=${5:-2}
args=(-t 8 -p 64 -n 32 -r 3)
for round in $(seq "$rounds"); do
  echo "## round $round, $(date +%H:%M:%S), load $(cut -d' ' -f1 /proc/loadavg)"
  "$llama" -m "$model" "${args[@]}" -o md 2>/dev/null | grep -E "pp64|tg32"
  for config in "mmap|$model|" "les-4g|$packed|--expert-cache-gib 4" "les-4g-prefetch|$packed|--expert-cache-gib 4 --prefetch" \
                "les-6g|$packed|--expert-cache-gib 6" "les-6g-prefetch|$packed|--expert-cache-gib 6 --prefetch" \
                "les-auto|$packed|" "les-auto-prefetch|$packed|--prefetch"; do
    IFS='|' read -r tag file flags <<<"$config"
    # shellcheck disable=SC2086
    "$inkling" bench -m "$file" "${args[@]}" $flags 2>/tmp/bench-vs-llama.err | grep -E "^\| (pp|tg)" | sed "s/^/$tag /"
    grep -h "expert cache" /tmp/bench-vs-llama.err | sed 's/^/    /' || true
  done
done
