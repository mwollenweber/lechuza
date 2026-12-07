"""Shared pytest configuration.

Adds the ``--live`` flag that enables tests marked ``live`` (they talk to the
real camera on the LAN) and provides fixtures for synthetic frames.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from api import localtime


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="run tests that talk to the real camera on the LAN",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="live camera tests need --live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def frame() -> NDArray[np.uint8]:
    """A deterministic 576x704 BGR test frame with a gradient and a bright block."""
    rng = np.random.default_rng(1234)
    img = rng.integers(0, 256, size=(576, 704, 3), dtype=np.uint8)
    img[100:300, 200:500] = (255, 255, 255)
    return img


@pytest.fixture
def dahua_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake DAHUA_USER / DAHUA_PASS for unit tests that never reach a camera."""
    monkeypatch.setenv("DAHUA_USER", "unit-user")
    monkeypatch.setenv("DAHUA_PASS", "unit-secret-pw")


@pytest.fixture
def live_dahua_env() -> dict[str, str]:
    """Credential variable names for live tests; skips if they are unset."""
    missing = [name for name in ("DAHUA_USER", "DAHUA_PASS") if not os.environ.get(name)]
    if missing:
        pytest.skip(f"live tests need {', '.join(missing)} in the environment")
    return {"host": os.environ.get("DAHUA_HOST", "192.168.86.52")}


@pytest.fixture(autouse=True)
def _isolate_root_logger() -> Iterator[None]:
    """Undo configure_logging() after each test.

    The CLI tests install a redacting filter on the root logger; left in
    place it would scrub later tests' log lines.
    """
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def display_zone() -> Iterator[Callable[[str], None]]:
    """Set the timezone the pages show times in; the default is put back afterwards."""
    yield localtime.configure
    localtime.configure()
