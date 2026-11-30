#!/usr/bin/env bash
# Smoke-test a running `inkling serve` with curl: one short request per endpoint.
# Usage: [IMAGE=file] scripts/smoke-server.sh [base-url]   (default http://127.0.0.1:8080)
set -euo pipefail
BASE=${1:-http://127.0.0.1:8080}
post() { curl -sS --fail-with-body -H 'Content-Type: application/json' -d "$2" "$BASE$1"; echo; }

echo '== health'; curl -sS --fail-with-body "$BASE/health"; echo
echo '== models'; curl -sS --fail-with-body "$BASE/v1/models"; echo
echo '== chat completions'
post /v1/chat/completions '{"messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":12,"reasoning_effort":"none"}'
echo '== chat completions, streamed'
curl -sS -N --fail-with-body -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
  -d '{"messages":[{"role":"user","content":"Say hello in one word."}],"max_tokens":12,"stream":true,"reasoning_effort":"none","stream_options":{"include_usage":true}}'
echo '== chat completions, forced tool call'
post /v1/chat/completions '{"messages":[{"role":"user","content":"Weather in Paris?"}],"max_tokens":40,"temperature":0,
  "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
  "tool_choice":{"type":"function","function":{"name":"get_weather"}}}'
echo '== completions'
post /v1/completions '{"prompt":"The capital of France is","max_tokens":8}'
echo '== messages'
post /v1/messages '{"model":"inkling","max_tokens":12,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Say hello in one word."}]}'
echo '== messages, streamed'
curl -sS -N --fail-with-body -H 'Content-Type: application/json' "$BASE/v1/messages" \
  -d '{"model":"inkling","max_tokens":12,"stream":true,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Say hello in one word."}]}'
echo '== count tokens'
post /v1/messages/count_tokens '{"model":"inkling","messages":[{"role":"user","content":"Say hello in one word."}]}'
if [[ -z ${IMAGE:-} ]]; then
  echo '== image without mmproj (expect 400)'
  curl -sS -o /dev/null -w '%{http_code}\n' -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
    -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}'
else
  # With `serve --mmproj`, IMAGE=<png or jpeg> sends one image through each API.
  case $IMAGE in *.png) TYPE=image/png ;; *) TYPE=image/jpeg ;; esac
  BODY=$(mktemp)
  trap 'rm -f "$BODY"' EXIT
  DATA=$(base64 -w0 "$IMAGE")
  echo '== chat completions, image_url data URI'
  printf '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:%s;base64,%s"}},{"type":"text","text":"Describe this image"}]}],"max_tokens":24,"temperature":0,"reasoning_effort":"none"}' \
    "$TYPE" "$DATA" > "$BODY"
  post /v1/chat/completions "@$BODY"
  echo '== messages, base64 image block'
  printf '{"model":"inkling","max_tokens":24,"temperature":0,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"%s","data":"%s"}},{"type":"text","text":"Describe this image"}]}]}' \
    "$TYPE" "$DATA" > "$BODY"
  post /v1/messages "@$BODY"
fi
