# Edge image: decodes the cameras and runs detection, ALPR and face detection
# on the site's own hardware; only events go to the API. Built for amd64 and
# arm64 (infra/edge/build.sh). Everything that persists lives under /data:
# the event store and spool (var/edge), and the model caches (HOME).
FROM python:3.14-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# insightface builds a Cython extension from its sdist; OpenCV needs libGL and GLib.
# apt over HTTPS: some networks block outbound port 80 (the image already has CA certs).
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra edge --no-install-project
COPY common ./common
COPY vision ./vision
COPY edge ./edge
RUN uv sync --frozen --no-dev --extra edge \
    && useradd --create-home --home-dir /data --uid 10001 edge \
    && mkdir -p /config && chown edge /data
ENV PATH="/app/.venv/bin:$PATH" HOME=/data
# The commit the image was built from; the agent reports it with each heartbeat.
ARG GIT_SHA=""
ENV LECHUZA_REVISION=$GIT_SHA
LABEL org.opencontainers.image.revision=$GIT_SHA
USER edge
# Relative paths in the config (data_dir: var/edge, hotlist.yaml) resolve here.
WORKDIR /data
VOLUME ["/data"]
# For `docker compose ps` only: Docker never restarts a container for being
# unhealthy. The agent's watchdog exits non-zero instead and the restart
# policy brings it back (edge/watchdog.py).
HEALTHCHECK --interval=30s --timeout=20s --start-period=180s --retries=3 \
    CMD ["edge", "health", "--config", "/config/edge.yaml"]
CMD ["edge", "run", "--config", "/config/edge.yaml"]
