#!/data/data/com.termux/files/usr/bin/bash
# Android/Termux launcher with optional native GPU/NPU sidecar.
#
# Native inference is provided by a sidecar process (llama.cpp with Vulkan,
# QNN/Genie, NeuroPilot, LiteRT or ExecuTorch). The Python backend talks to it
# over an OpenAI-compatible HTTP API. Set one of:
#   LITTLEBIT_ANDROID_SIDECAR_BIN + LITTLEBIT_ANDROID_MODEL
#   LITTLEBIT_ANDROID_SIDECAR_CMD  (full command string for custom runtimes)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v python >/dev/null 2>&1; then
  echo "Installing Python via pkg…" >&2
  pkg install -y python
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
PY="$("$PYTHON_BIN" "$ROOT/launchers/bootstrap.py")"

PORT="${LITTLEBIT_ANDROID_SIDECAR_PORT:-8080}"
: "${LITTLEBIT_ANDROID_SIDECAR_URL:=http://127.0.0.1:${PORT}/v1}"
export LITTLEBIT_ANDROID_SIDECAR_URL

HOME_DIR="${LITTLEBIT_HOME:-${HOME}/.littlebit-launcher}"
LOG_DIR="${HOME_DIR}/logs"
mkdir -p "$LOG_DIR"
SIDECAR_LOG="${LOG_DIR}/sidecar.log"

sidecar_ready() {
  "$PY" - <<'PYCHECK' >/dev/null 2>&1
import os, sys, urllib.request
url = os.environ.get("LITTLEBIT_ANDROID_SIDECAR_URL", "http://127.0.0.1:8080/v1").rstrip("/") + "/models"
try:
    urllib.request.urlopen(url, timeout=1).read()
    sys.exit(0)
except Exception:
    sys.exit(1)
PYCHECK
}

if [ "${LITTLEBIT_ANDROID_SIDECAR_ENABLED:-1}" != "0" ] && ! sidecar_ready; then
  echo "Starting native Android sidecar at ${LITTLEBIT_ANDROID_SIDECAR_URL}…" >&2
  if [ -n "${LITTLEBIT_ANDROID_SIDECAR_CMD:-}" ]; then
    nohup /bin/sh -c "$LITTLEBIT_ANDROID_SIDECAR_CMD" >"$SIDECAR_LOG" 2>&1 &
  elif [ -n "${LITTLEBIT_ANDROID_SIDECAR_BIN:-}" ] && [ -n "${LITTLEBIT_ANDROID_MODEL:-}" ]; then
    nohup "$LITTLEBIT_ANDROID_SIDECAR_BIN" \
      --model "$LITTLEBIT_ANDROID_MODEL" \
      --host 127.0.0.1 --port "$PORT" \
      --n-gpu-layers -1 >"$SIDECAR_LOG" 2>&1 &
  else
    echo "No sidecar configured; backend will use the setup helper until one is available." >&2
    echo "Set LITTLEBIT_ANDROID_SIDECAR_BIN + LITTLEBIT_ANDROID_MODEL," >&2
    echo "or LITTLEBIT_ANDROID_SIDECAR_CMD for a QNN/NeuroPilot/LiteRT sidecar." >&2
  fi

  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
    sidecar_ready && break
    sleep 1
  done
  if sidecar_ready; then
    echo "Native sidecar is ready." >&2
  else
    echo "Sidecar did not become ready in 30s. See ${SIDECAR_LOG}." >&2
  fi
fi

exec "$PY" -m littlebit_launcher serve "$@"
