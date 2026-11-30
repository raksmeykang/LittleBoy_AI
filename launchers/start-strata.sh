#!/usr/bin/env bash
# Start the LittleBoy AI backend. The Strata server is started from the
# Models tab ("Launch in Strata") or with `strata launch` itself.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PY="$("$PYTHON_BIN" "$ROOT/launchers/bootstrap.py")"

export LITTLEBIT_STRATA_ENABLED="${LITTLEBIT_STRATA_ENABLED:-1}"
export LITTLEBIT_STRATA_URL="${LITTLEBIT_STRATA_URL:-http://127.0.0.1:8080/v1}"

exec "$PY" -m littlebit_launcher serve "$@"
