#!/usr/bin/env bash
# Install the native launcher, desktop entry and (optionally) a user service.
# Usage: native/linux/install.sh [--no-build] [--service]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/192x192/apps"
BINARY="${BIN_DIR}/littleboy-ai"
DESKTOP="${APP_DIR}/littleboy-ai.desktop"
ICON="${ICON_DIR}/littleboy-ai.png"
SERVICE_DIR="${HOME}/.config/systemd/user"
SERVICE="${SERVICE_DIR}/littleboy-ai.service"

BUILD=1
SERVICE=0
for arg in "$@"; do
  case "$arg" in
    --no-build) BUILD=0 ;;
    --service) SERVICE=1 ;;
    -h|--help)
      echo "Usage: $0 [--no-build] [--service]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ "$BUILD" == "1" ]]; then
  bash "$ROOT/native/linux/build.sh"
fi

[[ -x "$ROOT/native/linux/bin/littleboy-ai" ]] || {
  echo "Missing binary; build first with native/linux/build.sh" >&2
  exit 1
}

mkdir -p "$BIN_DIR" "$APP_DIR" "$ICON_DIR"
install -m 755 "$ROOT/native/linux/bin/littleboy-ai" "$BINARY"
install -m 644 "$ROOT/littlebit_launcher/static/icon-192.png" "$ICON"

# Escape characters that are special inside a Desktop Entry Exec line.
escape_exec() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g; s/\$/\\$/g; s/`/\\`/g'
}
ROOT_ESC="$(escape_exec "$ROOT")"
BIN_ESC="$(escape_exec "$BINARY")"
ICON_ESC="$(escape_exec "$ICON")"

cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=LittleBoy AI (CLI)
Comment=Local chat, models, ComfyUI workflows and training
Exec=env LITTLEBIT_ROOT="$ROOT_ESC" "$BIN_ESC" start
Icon=$ICON_ESC
Terminal=false
Categories=Development;Utility;
StartupWMClass=littleboy-ai
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi

if [[ "$SERVICE" == "1" ]]; then
  mkdir -p "$SERVICE_DIR"
  cat > "$SERVICE" <<EOF
[Unit]
Description=LittleBoy AI backend container
After=network-online.target

[Service]
Type=simple
Environment=LITTLEBIT_ROOT=$ROOT
ExecStart=$BINARY start --no-open
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload || true
  echo "Service installed: $SERVICE (enable with: systemctl --user enable --now littleboy-ai)"
fi

echo "Installed:"
echo "  binary:  $BINARY"
echo "  desktop: $DESKTOP"
echo "  icon:    $ICON"
echo
"$BINARY" doctor || true
