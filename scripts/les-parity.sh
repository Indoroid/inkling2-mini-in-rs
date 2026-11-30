#!/usr/bin/env bash
# Bit-identical parity of LES expert streaming against the mmap fast path on the golden fixtures.
# Usage: scripts/les-parity.sh <inkling> <model.gguf> <packed.les.gguf> <out-dir>
set -euo pipefail
inkling=$1 model=$2 packed=$3 out=$4
fixtures=$(dirname "$0")/../tests/golden/forward.json
mapfile -t cases < <(python3 -I -c 'import json,sys; [print(c["name"]) for c in json.load(open(sys.argv[1]))]' "$fixtures")
configs=("mmap|$model|" "les4|$packed|--expert-cache-gib 4" "les4-prefetch|$packed|--expert-cache-gib 4 --prefetch"
         "les6|$packed|--expert-cache-gib 6" "unpacked4|$model|--expert-cache-gib 4")
status=0
for name in "${cases[@]}"; do
  prompt=$(python3 -I -c 'import json,sys; c=[c for c in json.load(open(sys.argv[1])) if c["name"]==sys.argv[2]][0]; print(c["prompt"], end="")' "$fixtures" "$name")
  raw=$(python3 -I -c 'import json,sys; c=[c for c in json.load(open(sys.argv[1])) if c["name"]==sys.argv[2]][0]; print("--raw" if c["raw"] else "")' "$fixtures" "$name")
  for config in "${configs[@]}"; do
    IFS='|' read -r tag file flags <<<"$config"
    dir=$out/$name/$tag
    mkdir -p "$dir"
    # shellcheck disable=SC2086
    "$inkling" run -m "$file" -n 32 -t 8 --prompt "$prompt" $raw $flags --capture "$dir" >"$dir/stdout" 2>"$dir/stderr"
    if [ "$tag" != mmap ]; then
      for f in prompt.ids logits.f32 decode.f32 greedy.ids; do
        if ! cmp -s "$out/$name/mmap/$f" "$dir/$f"; then echo "$name $tag: $f differs"; status=1; fi
      done
    fi
  done
  echo "$name: $(for c in "${configs[@]}"; do t=${c%%|*}; printf '%s %s; ' "$t" "$(grep -o '([0-9.]* tok/s)' "$out/$name/$t/stderr")"; done)"
done
exit $status
