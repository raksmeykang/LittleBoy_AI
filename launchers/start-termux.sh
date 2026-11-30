#!/data/data/com.termux/files/usr/bin/bash
# Android/Termux launcher. The backend runs on the phone; other devices can use its API.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v python >/dev/null 2>&1; then
  echo "Installing Python via pkg…" >&2
  pkg install -y python
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
PY="$("$PYTHON_BIN" "$ROOT/launchers/bootstrap.py")"

exec "$PY" -m littlebit_launcher serve "$@"
