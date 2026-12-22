"""The license a visitor agrees to before the pages show them anything (base.html).

Every page opens on a banner that asks the reader to accept the Lechuza
Community License and to confirm they are not law enforcement or a
surveillance company (section 1.11), nor working for either, nor one of the
parties the license names (section 1.10) or working for one. The agreement
is kept in the reader's browser under the license's version
(``api/static/consent.js``), so a new version asks again. The full text is
served at ``/license``, which the banner links to.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

VERSION = "1.2"
"""The version of ``LICENSE`` the banner asks for; a test holds the two together."""

# The repository's root, which is /app in the image (api/Dockerfile copies LICENSE there).
PATH = Path(__file__).resolve().parent.parent / "LICENSE"


@cache
def text() -> str | None:
    """The license, as distributed with the software; None when the file is not there."""
    try:
        return PATH.read_text(encoding="utf-8")
    except OSError:
        return None
