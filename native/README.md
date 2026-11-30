# Native launchers / app bundle

Same backend and UI everywhere; only the host-side launcher changes.

```
native app (GTK + WebKitGTK)          native CLI (Rust)
  ├─ Start / Stop / Reload buttons      ├─ start / stop / status / logs
  ├─ embeds the PWA in its own window   └─ manages the container
  └─ calls the CLI in the background
            │                                    │
            └───────────────┬────────────────────┘
                            ▼
        Kiri (preferred) or another Docker-compatible engine
                            ▼
        littleboy-ai:local → FastAPI backend + web UI on 127.0.0.1:8765
```

The PWA assets (`manifest.webmanifest`, `sw.js`, icons) are served by the
backend itself, so the container is self-contained. On Linux the native app
embeds that PWA in a WebKitGTK window — no external browser chrome, no terminal.

## Platform status

| Platform | Native app | Engine | UI hosting |
| --- | --- | --- | --- |
| Linux | GTK 3 + WebKitGTK 4.1 app, AppDir/AppImage bundle | Kiri context via `docker compose` | Embedded in native window |
| macOS | planned (AppKit + WKWebView) | Kiri's Docker socket | Embedded in native window |
| Windows | planned (WinUI/WebView2) | Kiri's named pipe / WSL2 | Embedded in native window |

The image, compose file, data volume and PWA assets are shared everywhere.

## Linux native app

### 1. Install Kiri

Kiri is a fast Docker-compatible runtime for macOS, Windows and Linux. On Linux
it runs as a systemd service with a socket at `/run/kiri/docker.sock` and a
Docker context named `kiri`.

- Download packages: <https://runkiri.com/download>
- Or: `curl -fsSL https://runkiri.com/install.sh | bash`

Membership of the `kiri` group is root-equivalent; only add trusted users.
The launcher also works with any other Docker engine if Kiri is not installed.

### 2. Install the app bundle

```bash
cd "/path/to/LittleBoy AI"
python3 native/generate-icons.py        # only needed to regenerate icons
native/linux/install-app.sh             # builds CLI + installs GTK app + desktop entry
```

This installs:

- `~/.local/bin/littleboy-ai` — the Rust container-management CLI
- `~/.local/bin/littleboy-ai-app` — wrapper that starts the native app
- `~/.local/share/littleboy-ai/littleboy_app.py` — GTK/WebKit app
- `~/.local/share/applications/littleboy-ai.desktop` — menu entry named **LittleBoy AI**

Click **LittleBoy AI** in your application menu, or run:

```bash
~/.local/bin/littleboy-ai-app
```

The window starts the container via the CLI (hiding the terminal work), shows a
startup splash while it waits for `/api/health`, then loads the UI inside the
WebKit view. The native header bar shows the app name **LittleBoy AI** and only
**Check for update** / **Update**. The window icon, dock icon and process name
also use the app name and red/white icon instead of `littleboy_app.py`.

Closing the window minimizes it to the system tray, keeping the backend running
in the background. Click the tray icon to show/hide the window; its menu has
**Show / Hide LittleBoy AI**, **Check for update** and **Quit LittleBoy AI**.
The tray uses `org.kde.StatusNotifierItem`, so it works on Wayland/GNOME with an
app-indicator extension, KDE and other Status Notifier hosts.

The **LLM model library** and **Media model library** cards use a native folder
picker. The chosen host directory is saved in `model-dirs.txt` under the launcher
data directory, bind-mounted into the container and scanned from the web UI.
The CLI equivalent is:

```bash
littleboy-ai mount-dirs --llm-dir ~/models --media-dir ~/ComfyUI/models --no-open
```

**Check for update** queries
`https://api.github.com/repos/raksmeykang/LittleBoy_AI/commits/main` and compares
that commit SHA with the local checkout (or the SHA recorded when a bundle was
packaged). When they differ, the button changes to **Update**. Clicking it
pulls/fetches the latest sources from
`https://github.com/raksmeykang/LittleBoy_AI`, rebuilds the container image and
restarts the backend. If GitHub is unreachable, it falls back to comparing local
source timestamps with the `littleboy.source-stamp` image label.

Equivalent CLI commands are `littleboy-ai check-update` and `littleboy-ai update`.
The last known SHA is stored in `~/.local/share/littleboy-ai/.littleboy-remote-sha`;
set `LITTLEBIT_LAUNCHER_HOME` to move it. Set `LITTLEBIT_APP_FILE` if a custom
install keeps `littleboy_app.py` somewhere unusual so updates can refresh it too.

### Debian/Ubuntu .deb installer

```bash
native/linux/build-deb.sh
sudo apt install ./native/linux/dist/littleboy-ai_0.1.0_amd64.deb
```

The package installs the CLI, GTK app, backend sources, icon and desktop entry.
Its `postinst` script **installs Kiri automatically when it is missing**, adds
the installing user to the `kiri` group, and refreshes desktop/icon caches.
Build the package on the target architecture (`amd64` or `arm64`).

The backend image also bundles a local Ollama server, a CPU-only ComfyUI server
and the Strata CLI. The entrypoint waits for the two servers before starting the
backend, so the Linux **Engine status** card reports llama.cpp, Ollama, Strata,
ComfyUI and the setup helper as ready on first load; a Strata model pack still
has to be downloaded and launched before chat works.

### 3. Portable AppDir / AppImage

```bash
native/linux/bundle-appdir.sh            # AppDir with CLI + app + backend sources
native/linux/bundle-appdir.sh --appimage # requires appimagetool in PATH
```

The AppDir bundles the backend sources needed to build the container, so the
only host requirements are Kiri/Docker, Python 3 with PyGObject and WebKitGTK.

### CLI-only install (optional)

```bash
native/linux/install.sh                  # desktop entry: "LittleBoy AI (CLI)"
littleboy-ai start --no-open             # container only
littleboy-ai open                        # frameless browser app window
littleboy-ai stop / restart / status / logs / doctor
```

The CLI prefers Chromium-family browsers for `--app=` mode; Firefox on Linux
falls back to a dedicated kiosk profile.

## Configuration

| Variable | Purpose |
| --- | --- |
| `LITTLEBIT_ROOT` | Project directory (set by the installed wrapper) |
| `LITTLEBIT_URL` | Backend URL, default `http://127.0.0.1:8765/` |
| `LITTLEBIT_LAUNCHER_BINARY` | CLI binary used by the GTK app |
| `LITTLEBIT_ICON` | Window icon path |
| `LITTLEBIT_DOCKER` | Docker-compatible CLI, default `docker` |
| `LITTLEBIT_DOCKER_CONTEXT` | Force a context such as `kiri` |
| `LITTLEBIT_BIND` | Host bind for port 8765, default `127.0.0.1` |
| `LITTLEBIT_LAUNCHER_HOME` | Per-app data directory (browser profile, last update SHA) |
| `LITTLEBIT_APP_FILE` | Installed `littleboy_app.py` path refreshed by `update` |

Data (models, settings, jobs) is in the `littlebit-data` Docker volume declared
in `docker-compose.yml`, so it survives restarts and can be shared across
launchers.
