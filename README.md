# LittleBoy AI

One backend for LittleBit models, Strata packs and ComfyUI workflows, with a different launcher for every platform and the same web UI + API everywhere.

```
┌──────────────────────────────────────────────────────────────┐
│  Launchers:  start.sh · start.command · start.ps1 · start.bat │
│     start-termux.sh · start-android.sh · start-strata.sh      │
│     Docker · python -m …                                      │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────┐
│  ONE BACKEND (FastAPI)                                        │
│  • Web UI (chat / models / ComfyUI / training / API / settings)│
│  • OpenAI-compatible API at /v1                               │
│  • Model manager (HF catalog, search, download, import)       │
│  • Engines: llama.cpp · Ollama · MLX · Android · Strata       │
│  • ComfyUI gateway at /comfy/api/… + /comfy/ws                │
│  • Training job runner (LittleBit-2 recipe + custom command)  │
└──────────────────────────────────────────────────────────────┘
```

## Quick start

### Linux

```bash
chmod +x launchers/start.sh
./launchers/start.sh
```

### macOS (Apple Silicon)

```bash
chmod +x launchers/start.command
./launchers/start.command
# For native MLX: LITTLEBIT_ENGINE=mlx ./launchers/start.command
```

### Windows

Double-click `launchers/start.bat`, or in PowerShell:

```powershell
.\launchers\start.ps1
```

### Android (Termux)

```bash
pkg install -y python git curl
bash launchers/start-termux.sh          # backend only
bash launchers/start-android.sh         # backend + optional native GPU/NPU sidecar
```

### Docker / any platform

```bash
docker compose up --build
# or
docker build -t littleboy-ai:local .
docker run -p 8765:8765 -v littlebit-data:/data littleboy-ai:local
```

### Native app launcher (Linux, Kiri container + embedded PWA)

```bash
native/linux/install-app.sh      # Rust CLI + GTK/WebKit app + desktop entry
~/.local/bin/littleboy-ai-app    # native window hosting the PWA

# or build a .deb (installs Kiri automatically if missing):
native/linux/build-deb.sh
sudo apt install ./native/linux/dist/littleboy-ai_0.1.0_amd64.deb
```

The app manages the Kiri container through the bundled Rust CLI and embeds the
web UI in its own WebKitGTK window (no browser chrome). Kiri is preferred
automatically when its Docker context exists; any working Docker engine also
works. See [native/README.md](native/README.md) for AppDir/AppImage packaging,
CLI-only install, Kiri setup and the macOS/Windows plan.

All shell launchers create `.venv`, install `requirements.txt`, then run the identical CLI:
`python -m littlebit_launcher serve --open`. The native launcher instead runs the
same backend inside the container and opens the web UI as a PWA app window.

The Python module, `LITTLEBIT_*` environment variables, `~/.littlebit-launcher` data directory and Docker image/volume names are retained after the rebrand so existing installs keep working.

Open <http://127.0.0.1:8765/> (or the URL printed in the terminal). API docs live at `/docs`.

## First chat in 3 steps

1. **Models → Curated catalog → Download** `LittleBit Qwen3 4B · Q4_K_M (GGUF)`.
   Or use **Freedom download** to search any Hugging Face repo and pick a file.
2. Wait for the download to finish in **Active downloads**, then click **Select** on the installed model.
3. **Chat** → choose the engine (Auto is fine) and send a message.

If no engine is installed, the backend still starts and the "setup helper" explains what to install — nothing silently pretends to run a model.

## Custom model directories

**LLM Models → LLM model library** and **Media Models → Media model library** let you
choose a manual directory, mount it into the backend container and scan it for
existing model files. In the native app, **Choose folder** opens a real folder
picker and applies the selection; **Use folder** applies a typed path.
**Scan library** registers model files found in that directory (and its
subfolders) without copying them. Downloads then go to the same directory.
Outside the native app, type a path that is already visible to the backend
container (for example under `/data`).

## Engines

| Engine | Models | Install | Notes |
| --- | --- | --- | --- |
| `llama_cpp` | `.gguf` | `pip install -r requirements-llama.txt` (uses prebuilt CPU wheels) | Local CPU/GPU inference via llama-cpp-python. Best default for the 4B GGUF release. |
| `ollama` | Ollama model names | Bundled in the container; `ollama pull qwen3:4b` | Also works with any Ollama-compatible HTTP host. Set the host in Settings. |
| `mlx` | MLX / Apple Silicon | `pip install -r requirements-mlx.txt` | macOS only; ~74 tok/s on M1 Max for the 4-bit LittleBit build. |
| `android` | Native sidecar models | Build/run an Android sidecar (below) | Vulkan GPU, Hexagon QNN, NeuroPilot, LiteRT or ExecuTorch. Models appear as `android:<name>`. |
| `strata` | Strata packs and supported GGUF | Strata CLI bundled in the container; `strata launch` | CUDA/HIP/SYCL/Metal engine with an OpenAI-compatible server. Models appear as `strata:<name>`. |
| `comfyui` | ComfyUI checkpoints/LoRA/VAE/… | ComfyUI server bundled in the container | Workflow-only bridge, **not a chat engine**. Selecting a ComfyUI model in Chat explains how to use `/comfy/api/prompt`. |
| `demo` | — | built in | Truthful setup instructions; no inference. |
| `auto` | all of the above | — | On Android, prefers the reachable native sidecar. Otherwise honors the model's saved engine hint, then picks by format: `.strata` → Strata, GGUF → llama.cpp (else Ollama/Strata), MLX → mlx-lm. |

The container starts a local Ollama server and a CPU-only ComfyUI server
automatically, so Linux reports all four native engines as ready. Strata is
reported ready when its bundled CLI is installed; download and launch a pack
from **LLM Models → Strata** before sending chat requests through it.

### Sub-1-bit LittleBit model list

**LLM Models → LittleBit models → Curated catalog** includes these Haverbex
experimental repository entries alongside the official LittleBit releases:

- [Qwen3.8-27B-LittleBit-0.1bit](https://huggingface.co/Haverbex/Qwen3.8-27B-LittleBit-0.1bit)
  — 0.1 target bpw for the MLP projections, ~21.6 GB stored weights.
- [Qwen3.8-27B-LittleBit-0.55bit](https://huggingface.co/Haverbex/Qwen3.8-27B-LittleBit-0.55bit)
  — 0.55 target bpw for the MLP projections, ~22.5 GB stored weights.

They use the repository's bundled custom loader, not GGUF, and the published
tests do not preserve the source model's task performance. The catalog
**Download** button now fetches the full repository (all shards, configs and
tokenizer files, excluding logs/evaluations) into one model directory. A tiny
README-only download is never registered as a completed model.

Each native app sends its host OS with every request (`X-LittleBoy-OS`), so the
**Engine status** card and engine selectors list only the engines for that OS:
Linux/Windows get llama.cpp, Ollama, Strata and ComfyUI; macOS also gets MLX;
Android gets the native sidecar, llama.cpp and Ollama; iOS gets MLX and Ollama.
The setup helper is always shown. Clients that do not report an OS keep the full
list.

Check what is available at any time:

```bash
python -m littlebit_launcher check
```

For hardware-accelerated llama.cpp builds (CUDA, Metal, Vulkan), follow the
[llama-cpp-python installation matrix](https://github.com/abetlen/llama-cpp-python#installation-with-hardware-acceleration)
inside `.venv`, then restart the launcher.

## Android hardware (GPU / NPU)

Python in Termux cannot call vendor NPU SDKs directly. The launcher therefore detects the chipset and bridges to a **native sidecar** over an OpenAI-compatible HTTP API (`http://127.0.0.1:8080/v1` by default). The sidecar owns the Vulkan/NPU kernels; the backend owns streaming, model management and the UI.

| Chipset family | Hardware | Practical path |
| --- | --- | --- |
| Snapdragon 8 Gen 1+ / 8 Elite | Adreno GPU + Hexagon NPU | llama.cpp with Vulkan (easiest), or QNN / Genie for NPU |
| Dimensity 9000+ / 9300 | Mali GPU + MediaTek APU | llama.cpp Vulkan, or NeuroPilot / Neuron SDK |
| Tensor G3 / G4 | Mali GPU + Google TPU | LiteRT delegate, Vulkan fallback |
| Exynos 1380 / 2400 | Mali GPU + NPU | llama.cpp Vulkan; ENN NPU support is limited |
| Older / mid-range | Adreno or Mali, no usable NPU | llama.cpp with Arm KleidiAI CPU kernels |

Start with a Vulkan llama.cpp sidecar:

```bash
# Build llama.cpp for android-aarch64 with -DGGML_VULKAN=ON using the Android NDK,
# then copy the resulting llama-server binary into the launcher bin directory.
LITTLEBIT_ANDROID_SIDECAR_BIN="$HOME/.littlebit-launcher/bin/llama-server" \
LITTLEBIT_ANDROID_MODEL="$HOME/models/littlebit-qwen3-4b-Q4_K_M.gguf" \
bash launchers/start-android.sh
```

For a vendor NPU runtime, provide the command that starts its OpenAI-compatible server:

```bash
LITTLEBIT_ANDROID_RUNTIME=qnn \
LITTLEBIT_ANDROID_SIDECAR_CMD="/path/to/qnn-llama-server --model /sdcard/model.gguf --port 8080" \
bash launchers/start-android.sh
```

Use `llama_vulkan`, `qnn`, `neuron`, `litert` or `executorch` for `LITTLEBIT_ANDROID_RUNTIME`. Detection and status are available at `GET /api/hardware` and in **Settings → Android hardware bridge**. Sidecar models appear in the Chat model picker as `Android · <name>` and in the API as `android:<name>`:

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"android:littlebit-qwen3-4b","messages":[{"role":"user","content":"Hi"}]}'
```

Caveats: detection reports what is *present*, not what is guaranteed to work — NPU kernels must be built for the exact SoC and OS image. Some vendors restrict NPU access to signed apps, so Vulkan GPU or KleidiAI CPU is often the reliable path. Model format must match the sidecar (GGUF for llama.cpp; QNN/NeuroPilot usually need converted artifacts). Training remains a desktop/GPU job.

## Strata models

[Strata](https://github.com/Niko1221/Strata) is a separate native engine for large GGUF/`.strata` packs (Inkling 2 Mini, Hy4-Flash, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B) on NVIDIA, AMD, Intel Arc, Apple Silicon and Strix Halo. This launcher does **not** reimplement those kernels: it downloads the packs, starts `strata launch` when asked, and proxies chat to Strata's OpenAI-compatible server.

### Setup

```bash
# Linux / macOS — no administrator rights needed
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh

# Windows PowerShell (open a new terminal afterwards)
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex

strata --version
bash launchers/start-strata.sh          # or use any other launcher
```

### Download and run a pack

1. **Models → Curated catalog** has official Strata packs: Inkling 2 Mini `SQ-10/15/20` and Hy4-Flash `SQ-64/96/128`. Pick one that fits your RAM/VRAM and download it.
2. In **Installed models**, click **Launch in Strata** on that pack (or run `strata launch --model-path <file> --yes --no-tui`). The request is logged under `~/.littlebit-launcher/logs/strata-launch-*.log`.
3. **Settings → Strata bridge** shows CLI status, launch status and the models the server exposes. Refresh until your model appears.
4. **Chat → Model** now lists `Strata · <name>`. Select it; the engine switches to `strata` automatically.

You can also launch a preset without downloading here:

```bash
strata launch --family qwen --model q2_0 --context 32k --yes --no-tui
```

The default server URL is `http://127.0.0.1:8080/v1`. If your Strata launch used another port, set that URL in **Settings → Strata bridge** (or `LITTLEBIT_STRATA_URL`). When Strata generated an API key, paste it into the API key field (or `LITTLEBIT_STRATA_API_KEY`); it is sent as a Bearer token and kept out of launch command lines. Use `strata launch --show-key` to read the key from Strata.

Clients can force the engine with the `strata:` prefix:

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"strata:<name>","messages":[{"role":"user","content":"Hi"}]}'
```

`GET /api/strata` reports status; `POST /api/strata/stop` calls `strata launch --stop`.

Caveats: `.strata`/sharded GGUF packs are often 10–115 GB, so check free disk space and memory before downloading. A matching filename is not proof that an arbitrary GGUF works in Strata — prefer the official catalog entries or files Strata itself recognizes. Compatibility depends on the exact GPU/backend; Strata may download an engine on first launch. The Android and Strata bridges default to port 8080, so disable the one you are not using if both are configured. Model licenses vary (Inkling is Apache 2.0; Hy4-Flash uses the Tencent Hy license).

## ComfyUI models and API gateway

The launcher manages **model files** for ComfyUI and exposes a **ComfyUI-compatible HTTP/WebSocket API**. It does not reimplement ComfyUI's sampling kernels: when you submit a workflow, the request is proxied to a running ComfyUI server. When that server is offline, read-only model discovery still works from local folders, but execution honestly fails with a hint to start ComfyUI.

### Setup

```bash
# Install/run ComfyUI normally, then point the launcher at it:
LITTLEBIT_COMFYUI_HOME=/path/to/ComfyUI \
LITTLEBIT_COMFYUI_URL=http://127.0.0.1:8188 \
python -m littlebit_launcher serve
```

Equivalent settings live in **Settings → ComfyUI bridge** (or `python -m littlebit_launcher config --set comfyui_home=…`). If `comfyui_home` is empty, a private tree at `~/.littlebit-launcher/comfyui` is used. `LITTLEBIT_COMFYUI_MODELS_DIR` overrides just the `models/` directory — useful if ComfyUI was started with `--models-directory`. Set `LITTLEBIT_COMFYUI_API_KEY` if the upstream server requires a Bearer token. Disable the bridge with `LITTLEBIT_COMFYUI_ENABLED=0`.

### Download into the right folder

1. **Models → Curated catalog** includes verified SDXL checkpoint, VAE, offset LoRA, SDXL Canny ControlNet and FLUX text encoders. Downloading one places the file directly in the matching ComfyUI folder (for example `models/checkpoints`), and it appears in the corresponding loader node.
2. **Freedom download** lets you pick any repo/file. Choose `ComfyUI model` as the format and a destination folder (`checkpoints`, `diffusion_models`, `loras`, `vae`, `controlnet`, `clip`, `clip_vision`, `embeddings`, `upscale_models`, …).
3. **Import** can copy a local file into a ComfyUI folder instead of leaving it where it is.

**ComfyUI → Model folders** shows every discovered folder and file, plus output images served through `/comfy/view`. Open **/comfy/** for a small bridge page, or **/comfy/ui** to proxy ComfyUI's own frontend through the launcher (requires a reachable ComfyUI server).

### Endpoints for a ComfyUI frontend

A ComfyUI frontend served from `/comfy/` derives its API base from the page path, so these are the routes it will call:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/comfy/api/models` | Folder names (legacy ComfyUI shape) |
| GET | `/comfy/api/models/{folder}` | Files in a folder |
| GET | `/comfy/api/experiment/models` | Enhanced folder info (name/folders/extensions/count) |
| GET | `/comfy/api/experiment/models/{folder}` | Files with size and path index |
| GET | `/comfy/api/object_info`, `/comfy/api/object_info/{node}` | Node definitions; local loader values are merged in |
| GET | `/comfy/api/embeddings`, `/comfy/api/features`, `/comfy/api/extensions`, `/comfy/api/system_stats` | Discovery/capabilities |
| GET/POST | `/comfy/api/prompt`, `/comfy/api/queue`, `/comfy/api/history`, `/comfy/api/interrupt`, `/comfy/api/free` | Workflow queue and control (proxied) |
| GET | `/comfy/view` | Output/input images |
| WS | `/comfy/ws` | Progress and execution events (proxied) |
| GET | `/api/comfyui/status`, `/api/comfyui/folders`, `/api/comfyui/outputs` | Launcher-side management/status (`/comfy/api/status` is an alias) |

When ComfyUI is reachable, requests are forwarded and the launcher merges its locally managed model files into the responses so both trees are visible. An external frontend can be pointed at `http://<this-machine>:8765/comfy` as its API base; it will use the same `/api/...`, `/ws` and `/view` surface.

Caveats: having a `.safetensors` file is not the same as having a working workflow — nodes, custom nodes and VRAM still come from the ComfyUI install. The fallback `object_info` is intentionally minimal and only describes installed loader models; it does not pretend to execute anything. SDXL files use the OpenRAIL++ license, the standalone VAE is MIT, and the FLUX text encoders are Apache 2.0. Workflow execution against a real ComfyUI server is not verified here; only the gateway contract is.

## Web UI

- **Chat** — streaming replies, system prompt, temperature/top-p/max tokens, model and engine selectors. Qwen3 `<think>…</think>` blocks are collapsed by default.
- **LLM Models → Loaded Models** — shows the active streaming source with a loading animation, lists models held by local engines, and unloads them on demand (including Ollama's server-side cache).
- **Models** — curated LittleBit, Strata and ComfyUI catalog, resumable Hugging Face downloads (including `.strata` and multi-file custom-loader repositories), arbitrary repo/file download, folder-aware ComfyUI downloads/imports, local path import without copying, one-click **Launch in Strata**, rename, delete, select default, live progress. The **Streaming now** card identifies the model currently answering.
- **ComfyUI** — server reachability, managed model folders, output images, link to the gateway page and to the proxied official frontend.
- **Training** — LittleBit-2 recipes (8B/4B) or a custom shell command, editable env vars, job list, stop/delete, streaming logs.
- **API** — base URL, endpoint table and ready-to-paste cURL/Python examples (including ComfyUI routes).
- **Settings** — engine, Ollama host, context size, GPU layers, server host/port, theme, Android sidecar, Strata URL/API key/CLI, ComfyUI URL/home/models dir/API key and server status. Values are written to `settings.json` in `LITTLEBIT_HOME` (the container's persistent `/data` volume); environment variables only seed first-run defaults and do not overwrite saved values.

## Client API

The backend is also an OpenAI-compatible server, so phone/tablet/other-device clients can use it:

```bash
# List models
curl http://127.0.0.1:8765/v1/models

# Chat (non-streaming)
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"Hi!"}]}'

# Native chat SSE
curl -N http://127.0.0.1:8765/api/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hi!"}],"stream":true}'

# Loaded models and the active stream
curl http://127.0.0.1:8765/api/loaded-models
curl -X POST http://127.0.0.1:8765/api/loaded-models/unload \
  -H "Content-Type: application/json" \
  -d '{"id":"path:/path/to/model.gguf"}'
```

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Explain 0.55 bits per weight."}],
).choices[0].message.content)
```

For image workflows the same process also speaks ComfyUI's API:

```bash
curl http://127.0.0.1:8765/comfy/api/models/checkpoints
curl http://127.0.0.1:8765/comfy/api/object_info | head -c 300
# Requires a running ComfyUI server:
curl -X POST http://127.0.0.1:8765/comfy/api/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt":{}}'
```

To reach it from other devices, set **Settings → Bind host** to `0.0.0.0` (or `LITTLEBIT_HOST=0.0.0.0`) and restart, then use `http://<this-machine-ip>:8765/v1` (or `/comfy`) in the client. CORS is allowed so browser clients on other devices work too. Only expose it on a trusted network — there is no authentication.

## Training

The Training tab clones [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) into `~/.littlebit-launcher/training/LittleBit` on first run and executes `bash train.sh` with the configured environment variables (matching the upstream `train.sh` defaults: `--quant_mod LittleBitLinear --eff_bit 0.55 --use_itq True --quant_func SmoothSign --residual True --l2l_loss_scale 10.0`).

Important caveats:

- This is research code: requires a CUDA GPU, PyTorch, and typically hours of distillation. On Windows, run the launcher under WSL for the preset jobs (or use the custom-command preset with Git Bash/WSL).
- The sub-1-bit Qwen3 checkpoints are **CC BY-NC 4.0** (non-commercial). The 4-bit GGUF/MLX builds are Apache 2.0.
- Training outputs are *not* automatically registered as chat models. Use the GGUF conversion tooling from the LittleBit community, then **Models → import** the resulting `.gguf`.
- The custom-command preset runs a shell command from the local browser session. Only use commands you trust.

## Data and configuration

Default data directory: `~/.littlebit-launcher` (legacy path kept for compatibility; override with `LITTLEBIT_HOME`):

```
models/       downloaded and imported model files
models.json   model registry
settings.json engine and server settings
jobs.json     training job history
logs/         training logs
training/     cloned LittleBit repository
comfyui/      default ComfyUI folder tree when no install is configured
```

CLI examples:

```bash
python -m littlebit_launcher serve --host 0.0.0.0 --port 8765 --open
python -m littlebit_launcher config --set engine=llama_cpp --set gpu_layers=-1
python -m littlebit_launcher open
python -m littlebit_launcher check
```

## Troubleshooting

- **"No inference engine is active"** — install an optional engine requirement file, or download the 4B GGUF model. The API and UI keep working meanwhile.
- **Download stuck/failed** — the partial file is kept as `*.part` and the next download resumes via HTTP Range. You can cancel and retry from the Models tab.
- **Ollama not detected** — check `http://127.0.0.1:11434/api/tags` and update the host in Settings.
- **Strata not detected** — run `strata --version` and `strata launch --status`, then check **Settings → Strata bridge**. A `401/403` means the server has an API key; paste it into the bridge. If the Android and Strata bridges share port 8080, disable the unused one.
- **ComfyUI says "fallback" or prompts fail** — check **Settings → ComfyUI bridge**: the URL must point at a running ComfyUI server (default `http://127.0.0.1:8188`). Model folders still work offline; only workflow execution needs the server. Set `comfyui_home` to the real install so both sides see the same files.
- **MLX says "requires macOS"** — expected on Linux/Windows; use llama.cpp or Ollama instead.
- **Qwen3 answers with long reasoning** — leave "Collapse `<think>` blocks" enabled, append `/no_think` to a message, or reduce max tokens.
- **Port in use** — `python -m littlebit_launcher serve --port 9000`, then open that port.

## Layout

```
littlebit_launcher/
  app.py             FastAPI app factory, static UI, CORS
  config.py          paths + persistent settings
  hardware.py        Android chip/GPU/NPU detection
  strata_control.py  Strata CLI launch/status/stop helpers
  comfyui.py         ComfyUI folders, discovery and API shapes
  catalog.py         curated LittleBit, Strata and ComfyUI catalog + HF discovery
  models.py          registry + folder-aware resumable downloads
  engines/           llama.cpp / Ollama / MLX / Android / Strata / ComfyUI / demo adapters
  training.py        job runner + log streaming
  routers/           system, models, chat, /v1 API, ComfyUI gateway, training
  static/            zero-build web UI (HTML/CSS/JS)
launchers/           per-platform entry points + shared bootstrap
```
