#!/usr/bin/env bash
# Start the API stack in Docker, then run the edge agent in the foreground.
# Extra arguments are passed to `edge run` (for example --run-for 60).
set -euo pipefail

cd "$(dirname "$0")"

# The repo lives in iCloud Drive; keep the venv in an iCloud-excluded directory.
unset VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT=.venv.nosync

docker compose up -d --build

set -a
# shellcheck disable=SC1091
source .env
set +a

exec uv run edge run --config edge.local.yaml --text-logs "$@"
