# Образ решения. В день хакатона BASE_IMAGE — базовый образ организатора
# (llama.cpp + Qwen3.5-0.8B). Здесь для примера — официальный образ llama-server.
ARG BASE_IMAGE=ghcr.io/ggml-org/llama.cpp:server
FROM ${BASE_IMAGE}

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/open_sample.csv data/open_sample.csv
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
