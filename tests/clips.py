"""Loader for recorded-clip fixtures under ``tests/fixtures`` (git LFS).

Clips are supplied by the operator and tracked with git LFS. A checkout
without ``git lfs pull`` holds small pointer files instead of video, so
:func:`clip_path` skips the calling test rather than feeding a pointer to
the decoder. See ``tests/fixtures/README.md`` for the clips the suite expects.
"""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"


def clip_path(name: str) -> Path:
    """Return the path to a fixture clip, or skip the test if it is unavailable.

    Args:
        name: File name under ``tests/fixtures``.

    Returns:
        The clip path, guaranteed to be real video rather than an LFS pointer.
    """
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"fixture clip {name} not present; see tests/fixtures/README.md")
    with path.open("rb") as handle:
        if handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            pytest.skip(f"fixture clip {name} is an LFS pointer; run `git lfs pull`")
    return path
