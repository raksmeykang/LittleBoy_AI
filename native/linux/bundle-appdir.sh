#!/usr/bin/env bash
# Assemble a portable AppDir (and optionally an AppImage) for the native app.
# Usage: native/linux/bundle-appdir.sh [--appimage] [--no-build]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${LITTLEBIT_APPDIR:-$ROOT/native/linux/dist/LittleBoy-AI.AppDir}"
BUILDDIR="$ROOT/native/linux"
APPBUILD=0
APPIMAGE=0

for arg in "$@"; do
  case "$arg" in
    --no-build) APPBUILD=1 ;;
    --appimage) APPIMAGE=1 ;;
    -h|--help)
      echo "Usage: $0 [--appimage] [--no-build]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ "$APPBUILD" == "0" ]]; then
  bash "$BUILDDIR/build.sh"
fi
[[ -x "$BUILDDIR/bin/littleboy-ai" ]] || {
  echo "Missing CLI binary; build first with native/linux/build.sh" >&2
  exit 1
}

rm -rf "$OUT"
mkdir -p \
  "$OUT/usr/bin" \
  "$OUT/usr/share/littleboy-ai" \
  "$OUT/usr/share/littleboy-ai/project" \
  "$OUT/usr/share/applications"

install -m 755 "$BUILDDIR/bin/littleboy-ai" "$OUT/usr/bin/littleboy-ai"
install -m 644 "$BUILDDIR/app/littleboy_app.py" "$OUT/usr/share/littleboy-ai/littleboy_app.py"
install -m 644 "$ROOT/littlebit_launcher/static/icon-192.png" "$OUT/usr/share/littleboy-ai/icon-192.png"

# Bundle the backend sources needed to build the container image.
tar -cf - --exclude='__pycache__' --exclude='*.pyc' -C "$ROOT" \
  Dockerfile docker-compose.yml requirements.txt requirements-llama.txt requirements-mlx.txt littlebit_launcher \
  | tar -xf - -C "$OUT/usr/share/littleboy-ai/project"

# Baseline commit so the first update check knows which version was bundled.
if git -C "$ROOT" rev-parse HEAD >/dev/null 2>&1; then
  git -C "$ROOT" rev-parse HEAD > "$OUT/usr/share/littleboy-ai/project/.littleboy-remote-sha"
fi

cat > "$OUT/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LITTLEBIT_ROOT="$HERE/usr/share/littleboy-ai/project"
export LITTLEBIT_LAUNCHER_BINARY="$HERE/usr/bin/littleboy-ai"
export LITTLEBIT_ICON="$HERE/usr/share/littleboy-ai/icon-192.png"
exec python3 "$HERE/usr/share/littleboy-ai/littleboy_app.py" "$@"
EOF
chmod 755 "$OUT/AppRun"
ln -sf usr/share/littleboy-ai/icon-192.png "$OUT/.DirIcon"

cat > "$OUT/usr/share/applications/littleboy-ai.desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=LittleBoy AI
Comment=Native app for local chat, models and workflows
Exec=AppRun
Icon=littleboy-ai
Terminal=false
Categories=Development;Utility;
StartupWMClass=littleboy-ai
EOF

echo "AppDir ready: $OUT"

if [[ "$APPIMAGE" == "1" ]]; then
  if command -v appimagetool >/dev/null 2>&1; then
    DEST="$ROOT/native/linux/dist/LittleBoy-AI-x86_64.AppImage"
    appimagetool "$OUT" "$DEST"
    echo "AppImage ready: $DEST"
  else
    echo "appimagetool not found. Download it from https://appimage.org, then run:"
    echo "  appimagetool \"$OUT\" \"$ROOT/native/linux/dist/LittleBoy-AI-x86_64.AppImage\""
  fi
fi
