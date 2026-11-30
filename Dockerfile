FROM python:3.12-slim

ARG LITTLEBIT_SOURCE_STAMP=0
LABEL littleboy.source-stamp=${LITTLEBIT_SOURCE_STAMP}

ENV PYTHONUNBUFFERED=1 \
    LITTLEBIT_HOST=0.0.0.0 \
    LITTLEBIT_PORT=8765 \
    LITTLEBIT_HOME=/data \
    LITTLEBIT_OLLAMA_HOST=http://127.0.0.1:11434 \
    LITTLEBIT_COMFYUI_URL=http://127.0.0.1:8188 \
    LITTLEBIT_COMFYUI_HOME=/opt/ComfyUI \
    OLLAMA_HOST=127.0.0.1:11434 \
    PATH=/root/.local/bin:/usr/local/bin:$PATH

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential ca-certificates curl git zstd \
    && rm -rf /var/lib/apt/lists/*

# Ollama gives the launcher a local OpenAI/Ollama-compatible inference server.
RUN curl -fsSL https://ollama.com/install.sh | sh

# Strata's terminal CLI can launch packs when the user downloads one.
RUN curl -fsSL --connect-timeout 15 --max-time 180 \
      https://github.com/Niko1221/Strata/releases/latest/download/install.sh \
      -o /tmp/strata-install.sh \
    && sh /tmp/strata-install.sh \
    && rm -f /tmp/strata-install.sh \
    && (ln -sf /root/.local/bin/strata /usr/local/bin/strata || true)

WORKDIR /app
COPY requirements.txt requirements-llama.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-llama.txt

# ComfyUI runs CPU-only inside the backend container. Models still come from
# the configured Media Models directory.
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
       torch torchvision torchaudio \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
       comfyui-frontend-package comfyui-workflow-templates comfyui-embedded-docs \
       torchsde einops "transformers>=4.50.3" "tokenizers>=0.13.3" sentencepiece \
       "safetensors>=0.4.2" "aiohttp>=3.11.8" "yarl>=1.18.0" pyyaml \
       "Pillow>=10.1.0" scipy tqdm psutil alembic "SQLAlchemy>=2.0.0" filelock \
       requests "simpleeval>=1.0.0" blake3 kornia spandrel \
       "pydantic~=2.0" "pydantic-settings~=2.0" \
       comfy-aimdo comfy-kitchen comfy-angle "av>=17.1.0" PyOpenGL

COPY . .
RUN chmod +x /app/docker/entrypoint.sh

VOLUME ["/data"]
EXPOSE 8765

CMD ["/app/docker/entrypoint.sh"]
