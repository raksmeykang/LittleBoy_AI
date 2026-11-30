#!/usr/bin/env bash
# Start the optional local engine services before the LittleBoy backend.
set -u

export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

if command -v ollama >/dev/null 2>&1; then
  ollama serve > /var/log/littleboy-ollama.log 2>&1 &
fi

if [ -f /opt/ComfyUI/main.py ]; then
  python /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --cpu \
    > /var/log/littleboy-comfyui.log 2>&1 &
fi

# Wait for the bundled services so the first /api/engines call sees them ready.
wait_for() {
  label="$1"
  url="$2"
  attempts="$3"
  i=0
  until python -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1).read(1)' "$url" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge "$attempts" ]; then
      echo "LittleBoy: timed out waiting for $label at $url" >&2
      return 0
    fi
    sleep 1
  done
}

if command -v ollama >/dev/null 2>&1; then
  wait_for "Ollama" "http://${OLLAMA_HOST%/}/api/tags" 30
fi
if [ -f /opt/ComfyUI/main.py ]; then
  wait_for "ComfyUI" "${LITTLEBIT_COMFYUI_URL:-http://127.0.0.1:8188}" 90
fi

exec python -m littlebit_launcher serve
