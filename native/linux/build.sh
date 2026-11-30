#!/usr/bin/env bash
# Build the native Linux launcher binary.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CARGO_BIN="${CARGO:-cargo}"
OUT_DIR="${LITTLEBIT_NATIVE_BIN:-$ROOT/native/linux/bin}"

"$CARGO_BIN" build --release --manifest-path "$ROOT/native/linux/Cargo.toml"
mkdir -p "$OUT_DIR"
install -m 755 "$ROOT/native/linux/target/release/littleboy-ai" "$OUT_DIR/littleboy-ai"

echo "Built $OUT_DIR/littleboy-ai"
