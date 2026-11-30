FROM python:3.12-slim

ARG LITTLEBIT_SOURCE_STAMP=0
LABEL littleboy.source-stamp=${LITTLEBIT_SOURCE_STAMP}

ENV PYTHONUNBUFFERED=1 \
    LITTLEBIT_HOST=0.0.0.0 \
    LITTLEBIT_PORT=8765 \
    LITTLEBIT_HOME=/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-llama.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-llama.txt
COPY . .

VOLUME ["/data"]
EXPOSE 8765

CMD ["python", "-m", "littlebit_launcher", "serve"]
