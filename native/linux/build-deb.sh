#!/usr/bin/env bash
# Build a Debian/Ubuntu .deb for the native LittleBoy AI app.
# The package post-install step installs Kiri automatically when missing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILDDIR="$ROOT/native/linux"
DIST="$BUILDDIR/dist"
VERSION="${LITTLEBIT_VERSION:-$(sed -n 's/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$BUILDDIR/Cargo.toml" | head -n1)}"
ARCH="$(dpkg --print-architecture)"
PKG="littleboy-ai"
STAGE="$DIST/deb-${PKG}_${VERSION}_${ARCH}"

command -v dpkg-deb >/dev/null || { echo "dpkg-deb is required" >&2; exit 1; }
[[ -n "$VERSION" ]] || { echo "could not determine version" >&2; exit 1; }

if [[ ! -x "$BUILDDIR/bin/littleboy-ai" ]]; then
  bash "$BUILDDIR/build.sh"
fi

cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

rm -rf "$STAGE"
mkdir -p \
  "$STAGE/DEBIAN" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/share/littleboy-ai/project" \
  "$STAGE/usr/share/applications" \
  "$STAGE/usr/share/icons/hicolor/192x192/apps"

install -m 755 "$BUILDDIR/bin/littleboy-ai" "$STAGE/usr/bin/littleboy-ai"
install -m 644 "$BUILDDIR/app/littleboy_app.py" "$STAGE/usr/share/littleboy-ai/littleboy_app.py"
install -m 644 "$ROOT/littlebit_launcher/static/icon-192.png" \
  "$STAGE/usr/share/littleboy-ai/icon-192.png"
install -m 644 "$ROOT/littlebit_launcher/static/icon-192.png" \
  "$STAGE/usr/share/icons/hicolor/192x192/apps/littleboy-ai.png"

# Backend sources needed by docker compose to build the container image.
tar -cf - --exclude='__pycache__' --exclude='*.pyc' -C "$ROOT" \
  Dockerfile docker-compose.yml requirements.txt requirements-llama.txt requirements-mlx.txt littlebit_launcher \
  | tar -xf - -C "$STAGE/usr/share/littleboy-ai/project"

# Baseline commit so the first update check knows which version was packaged.
if git -C "$ROOT" rev-parse HEAD >/dev/null 2>&1; then
  git -C "$ROOT" rev-parse HEAD > "$STAGE/usr/share/littleboy-ai/project/.littleboy-remote-sha"
fi

cat > "$STAGE/usr/bin/littleboy-ai-app" <<'EOF'
#!/bin/bash
export LITTLEBIT_ROOT=/usr/share/littleboy-ai/project
export LITTLEBIT_LAUNCHER_BINARY=/usr/bin/littleboy-ai
export LITTLEBIT_ICON=/usr/share/icons/hicolor/192x192/apps/littleboy-ai.png
exec -a "LittleBoy AI" python3 /usr/share/littleboy-ai/littleboy_app.py "$@"
EOF
chmod 755 "$STAGE/usr/bin/littleboy-ai-app"

cat > "$STAGE/usr/share/applications/littleboy-ai.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Version=1.0
Name=LittleBoy AI
Comment=Native app for local chat, models and workflows
Exec=/usr/bin/littleboy-ai-app
Icon=littleboy-ai
Terminal=false
Categories=Development;Utility;
StartupWMClass=littleboy-ai
EOF

cat > "$STAGE/DEBIAN/control" <<EOF
Package: $PKG
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Depends: python3:any, python3-gi, gir1.2-gtk-3.0, gir1.2-webkit2-4.1
Recommends: docker.io
Maintainer: LittleBoy AI <littleboy@example.invalid>
Description: Native desktop app for LittleBoy AI
 Runs the LittleBoy AI backend in a Kiri/Docker container and hosts the web UI
 in a native GTK/WebKit window. Kiri is installed automatically if missing.
EOF

cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi

kiri_present() {
  command -v kiri >/dev/null 2>&1 && return 0
  [ -S /run/kiri/docker.sock ] && return 0
  [ -d /usr/share/kiri ] && return 0
  return 1
}

if ! kiri_present; then
  echo "LittleBoy AI: Kiri not found — installing Kiri..."
  if ! command -v curl >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
      DEBIAN_FRONTEND=noninteractive apt-get update -qq || true
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl || true
    fi
  fi
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL https://runkiri.com/install.sh | sh || \
      echo "LittleBoy AI: Kiri install failed; see https://runkiri.com/download" >&2
  else
    echo "LittleBoy AI: curl unavailable; install Kiri from https://runkiri.com/download" >&2
  fi
fi

if [ -n "${SUDO_USER:-}" ] && getent group kiri >/dev/null 2>&1; then
  usermod -aG kiri "$SUDO_USER" || true
  echo "LittleBoy AI: added $SUDO_USER to the kiri group (log out/in to apply)."
fi

# Give Kiri a moment to register its Docker context before the first launch.
if command -v docker >/dev/null 2>&1 && ! docker context ls --format '{{.Name}}' 2>/dev/null | grep -qx kiri; then
  echo "LittleBoy AI: if Kiri is not the default Docker context, run:"
  echo "  docker context use kiri"
fi

exit 0
EOF

cat > "$STAGE/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
exit 0
EOF

chmod 755 "$STAGE/DEBIAN/postinst" "$STAGE/DEBIAN/postrm"

# Normalise package file modes.
find "$STAGE" -type d -exec chmod 755 {} +
find "$STAGE" -type f -exec chmod 644 {} +
chmod 755 \
  "$STAGE/usr/bin/littleboy-ai" \
  "$STAGE/usr/bin/littleboy-ai-app" \
  "$STAGE/DEBIAN/postinst" \
  "$STAGE/DEBIAN/postrm"

mkdir -p "$DIST"
DEB="$DIST/${PKG}_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$DEB" >/dev/null

echo "Built $DEB"
echo "Install with: sudo apt install $DEB"
