# The repo lives in iCloud Drive, which flags files hidden and breaks Python 3.14 .pth loading.
# Keep the venv in an iCloud-excluded .nosync directory; see docs/DECISIONS.md.
export UV_PROJECT_ENVIRONMENT := .venv.nosync

.PHONY: sync lint format typecheck test test-live check run-edge backfill purge up down logs api

sync:
	uv sync --extra edge --extra api

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run pylint vision edge api worker common tests

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy vision edge api worker common

test:
	uv run pytest

test-live:
	uv run pytest --live tests/live

check: lint typecheck test

run-edge:
	uv run edge run --config edge.local.yaml

backfill:
	uv run edge backfill --config edge.local.yaml

purge:
	uv run edge purge --config edge.local.yaml

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api worker

worker:
	uv run python -m worker.face

api:
	uv run uvicorn api.main:app --reload --port 8001
