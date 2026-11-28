# The API: FastAPI + the model, CPU only. Build from the repo root:
#   docker build -f server/Dockerfile -t mini-llm-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only PyTorch (no CUDA libraries: ~5x smaller). Pinned for reproducible builds.
ARG TORCH_VERSION=2.15.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

# Exact versions from the lock file (see server/requirements.txt for how to
# regenerate it). REQUIREMENTS=server/requirements.txt installs the latest instead.
ARG REQUIREMENTS=server/requirements.lock
COPY server/requirements.txt server/requirements.lock server/
RUN pip install -r "${REQUIREMENTS}"

# Only the code the server needs (no training scripts, data or checkpoints).
COPY minillm/ minillm/
COPY server/ server/

# Run as an unprivileged user. /data (chat database) and /cache (model download)
# are volumes; creating them here gives the volumes this user as owner.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /cache/huggingface \
    && chown -R app:app /data /cache
USER app

ENV DEVICE=cpu \
    QUANTIZE=int8-keephead \
    DB_PATH=/data/chats.db \
    HF_HOME=/cache/huggingface

EXPOSE 8000

# "Healthy" = the server answers. /api/health also says whether the model is
# downloading / loading / ready, which the web page shows.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

# Exactly one worker: the model lives in this process's memory.
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
