"""API test fixtures: a throwaway Postgres (testcontainers) and a mocked S3 (moto).

The Postgres container is started once per session and each test runs in
a fresh schema via Alembic downgrade/upgrade. Tests are skipped when
Docker is not available.
"""

# pylint: disable=redefined-outer-name,wrong-import-position

from __future__ import annotations

import os
from collections.abc import Iterator

# Fake credentials and no profile files, set before boto3 is imported anywhere:
# the API builds its S3 client at import time and must not pick up the
# developer's real AWS login configuration.
os.environ["AWS_ACCESS_KEY_ID"] = "test"
os.environ["AWS_SECRET_ACCESS_KEY"] = "test"
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
os.environ["AWS_CONFIG_FILE"] = "/dev/null"
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "/dev/null"
os.environ.pop("AWS_PROFILE", None)
# Colima exposes the Docker socket at /var/run/docker.sock inside its VM; the
# host-side path testcontainers guesses cannot be bind-mounted into Ryuk.
os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from moto import mock_aws
from sqlalchemy import text

from api.main import create_app
from api.settings import Settings

AGENT_KEY = "test-agent-key-0123456789"
ADMIN_USER = "admin"
ADMIN_PASSWORD = "test-admin-password-0123"
VIEWER_USER = "viewer"
VIEWER_PASSWORD = "viewer-password-1"
BUCKET = "lechuza-test"
SAME_ORIGIN = {"Origin": "http://test"}
"""What a browser sends with every form post from these pages; writes without it are refused."""


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    try:
        from testcontainers.postgres import PostgresContainer  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
    except ImportError:  # pragma: no cover
        pytest.skip("testcontainers not installed")
    try:
        container = PostgresContainer("pgvector/pgvector:pg16", driver="psycopg")
        container.start()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        pytest.skip(f"docker not available: {type(exc).__name__}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture
def settings(database_url: str) -> Iterator[Settings]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")
    with mock_aws():
        import boto3  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        boto3.client("s3").create_bucket(Bucket=BUCKET)
        yield Settings(
            database_url=database_url,
            s3_bucket=BUCKET,
            aws_endpoint_url=None,
            s3_endpoint_url=None,
            s3_public_endpoint_url=None,
            agent_key=AGENT_KEY,
            agent_id="default",
            presign_ttl_s=300,
            face_queue="",
            face_threshold=0.45,
            unknown_retention_days=7,
            admin_username=ADMIN_USER,
            admin_password=ADMIN_PASSWORD,
        )
    command.downgrade(cfg, "base")


@pytest.fixture
def app(settings: Settings) -> Iterator[FastAPI]:
    application = create_app(settings)
    yield application
    application.state.engine.dispose()


@pytest.fixture
def client(app: FastAPI) -> Iterator[httpx.Client]:
    """Signed in as the bootstrap admin, so the UI's write forms work."""
    # TestClient runs the lifespan (agent key and admin bootstrap) on enter.
    with TestClient(app, base_url="http://test", headers=SAME_ORIGIN) as http:
        login(http, ADMIN_USER, ADMIN_PASSWORD)
        yield http


@pytest.fixture
def viewer(app: FastAPI, client: httpx.Client) -> Iterator[httpx.Client]:
    """Signed in with the view-only ``user`` role."""
    created = client.post(
        "/users/new",
        data={"username": VIEWER_USER, "password": VIEWER_PASSWORD, "role": "user"},
        follow_redirects=False,
    )
    assert created.status_code == 303
    with TestClient(app, base_url="http://test", headers=SAME_ORIGIN) as http:
        login(http, VIEWER_USER, VIEWER_PASSWORD)
        yield http


@pytest.fixture
def anon(app: FastAPI) -> Iterator[httpx.Client]:
    """A visitor who has not signed in."""
    with TestClient(app, base_url="http://test", headers=SAME_ORIGIN) as http:
        yield http


def login(http: httpx.Client, username: str, password: str) -> httpx.Response:
    """Sign in through the form; the session cookie stays on the client."""
    return http.post(
        "/login", data={"username": username, "password": password}, follow_redirects=False
    )


@pytest.fixture
def agent_headers() -> dict[str, str]:
    return {"X-Agent-Key": AGENT_KEY}


def truncate_all(database_url: str) -> None:
    """Helper for tests that need an empty database mid-test."""
    from api.db import make_engine  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    engine = make_engine(database_url)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE label, hotlist_hit, plate_read, event, camera, agent"))
    engine.dispose()
