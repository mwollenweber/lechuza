# API image: FastAPI + SQLAlchemy + Alembic. Same image locally and on Fargate.
FROM python:3.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
# Only the api extra; no OpenCV or ONNX in this image.
RUN uv sync --frozen --no-dev --extra api --no-install-project
COPY api ./api
COPY common ./common
COPY vision/__init__.py vision/plates.py ./vision/
COPY alembic.ini ./
RUN uv sync --frozen --no-dev --extra api
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=6 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["sh", "-c", "if [ \"$RUN_MIGRATIONS\" = 1 ]; then alembic upgrade head; fi && uvicorn api.main:app --host 0.0.0.0 --port 8000"]
