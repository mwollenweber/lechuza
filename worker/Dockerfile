# Worker image: InsightFace + ONNX Runtime on CPU. Same image locally and on Fargate.
FROM python:3.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# insightface builds a Cython extension from its sdist.
# apt over HTTPS: some networks block outbound port 80 (the image already has CA certs).
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra api --extra worker --no-install-project
COPY api ./api
COPY common ./common
COPY vision ./vision
COPY worker ./worker
COPY alembic.ini ./
RUN uv sync --frozen --no-dev --extra api --extra worker
ENV PATH="/app/.venv/bin:$PATH" INSIGHTFACE_HOME=/models
VOLUME ["/models"]
CMD ["python", "-m", "worker.face"]
