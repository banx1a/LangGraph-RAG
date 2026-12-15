# 用 Debian slim 而不是 alpine：torch / sentence-transformers 的 Linux wheel
# 在 glibc 环境下最稳，alpine 的 musl 容易缺库。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4

WORKDIR /app

# torch 的 CPU wheel 依赖 libgomp；slim 镜像默认没有。
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先只复制依赖文件，利用 Docker 层缓存：
# 只要 requirements.txt 没变，重建时就不会重复下载几个 GB 的 torch。
COPY requirements.txt .

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN python -m pip install --upgrade pip --index-url "$PIP_INDEX_URL" \
    && python -m pip install --index-url "$TORCH_INDEX_URL" --extra-index-url "$PIP_INDEX_URL" "torch==2.15.0+cpu" \
    && python -m pip install --index-url "$PIP_INDEX_URL" -r requirements.txt

# 只复制代码；数据、索引、模型都不进镜像，运行时用 volume 挂载。
COPY app ./app

RUN mkdir -p /app/storage /app/data

EXPOSE 8000

# Qdrant 本地模式是单进程文件锁，必须 workers=1。
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
