#!/bin/bash
# macOS launcher — double-click this file in Finder, or run it from a terminal.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PY="$("$PYTHON_BIN" "$ROOT/launchers/bootstrap.py")"

exec "$PY" -m littlebit_launcher serve --open "$@"
