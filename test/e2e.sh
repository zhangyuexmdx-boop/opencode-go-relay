#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

RELAY_EXE="target/release/opencode-go-relay.exe"
if [ ! -f "$RELAY_EXE" ]; then
  echo "missing binary: $RELAY_EXE"
  exit 1
fi

node test/mock-upstream.js > test/mock.log 2>&1 &
mock_pid=$!
RELAY_CONFIG="$PWD/test/config.mock.json" "$RELAY_EXE" > test/relay.out 2>&1 &
relay_pid=$!
trap 'kill $mock_pid $relay_pid 2>/dev/null' EXIT

for _ in $(seq 1 60); do
  curl -fsS "http://127.0.0.1:18788/health" >/dev/null 2>&1 && break
  sleep 0.5
done

echo "== health"
curl -s "http://127.0.0.1:18788/health"
echo
echo "== derived session (expect bfd6dd622ebe5fc21d991303018f59642c35a50e)"
curl -s -X POST "http://127.0.0.1:18788/v1/chat/completions" \
  -H 'content-type: application/json' \
  -d '{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hello"}]}'
echo
echo "== explicit session + query preserved once"
curl -s -X POST "http://127.0.0.1:18788/v1/chat/completions?x=1" \
  -H 'content-type: application/json' \
  -H 'x-opencode-session: client-session-abc' \
  -d '{"model":"m2","messages":[{"role":"user","content":"world"}]}'
echo
echo "== mock received"
cat test/mock.log
echo "== relay stdout"
cat test/relay.out
