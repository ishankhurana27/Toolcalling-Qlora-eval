#!/usr/bin/env bash
# Download the two GGUFs, start one llama-server per model, then the Gradio app.
set -euo pipefail

python download_models.py   # -> models/v2.gguf, models/base.gguf

THREADS="${LLAMA_THREADS:-2}"
for spec in "v2:8081" "base:8082"; do
  name="${spec%%:*}"; port="${spec##*:}"
  /opt/llama/llama-server -m "models/${name}.gguf" --host 127.0.0.1 --port "$port" \
      -c 4096 -t "$THREADS" --parallel 1 > "/tmp/llama-${name}.log" 2>&1 &
done

for port in 8081 8082; do
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${port}/health" > /dev/null && break
    sleep 1
  done
  curl -sf "http://127.0.0.1:${port}/health" > /dev/null || { tail -50 /tmp/llama-*.log; exit 1; }
done

exec python app.py
