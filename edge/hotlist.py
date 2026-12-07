"""Hot lists and the ignore list, loaded from a YAML file that can change at runtime.

``lists`` name plates to alert on; ``ignore`` names plates to drop before
they are tracked, for example a street sign the OCR keeps reading or the
household's own cars, which the design says the pipeline should not record.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from vision.alpr import normalize_plate

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Hotlist:
    """A named list of plates with an optional note."""

    name: str
    plates: tuple[str, ...]
    note: str = ""

    def __init__(self, name: str, plates: Sequence[str], note: str = "") -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "plates", tuple(plates))
        object.__setattr__(self, "note", note)


@dataclass(frozen=True)
class HotlistHit:
    """A plate read that matched a hot list entry."""

    hotlist: str
    plate: str
    """The entry as written in the hot list."""
    normalized: str
    note: str

    @property
    def record(self) -> dict[str, object]:
        """Plain mapping stored on the event."""
        return {
            "hotlist": self.hotlist,
            "plate": self.plate,
            "normalized": self.normalized,
            "note": self.note,
        }


@dataclass(frozen=True)
class HotlistFile:
    """Contents of a hot list file (or the API's rules)."""

    lists: tuple[Hotlist, ...]
    ignore: tuple[str, ...]

    def __init__(self, lists: Sequence[Hotlist], ignore: Sequence[str]) -> None:
        object.__setattr__(self, "lists", tuple(lists))
        object.__setattr__(self, "ignore", tuple(ignore))


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True)) if len(a) == len(b) else 99


class HotlistMatcher:
    """Match normalized plate reads against hot lists and the ignore list.

    Args:
        hotlists: The lists to match against.
        max_distance: Characters allowed to differ (same length only); 0 is exact.
        ignore: Plates to drop; matched with the same tolerance.
    """

    def __init__(
        self, hotlists: Sequence[Hotlist], max_distance: int = 0, ignore: Sequence[str] = ()
    ) -> None:
        self._entries: list[tuple[str, str, str, str]] = []
        for hotlist in hotlists:
            for plate in hotlist.plates:
                normalized = normalize_plate(plate)
                if normalized:
                    self._entries.append((normalized, hotlist.name, plate, hotlist.note))
        self._ignore = [(normalize_plate(p), p) for p in ignore if normalize_plate(p)]
        self.max_distance = max_distance

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def ignored_count(self) -> int:
        """Number of ignore entries."""
        return len(self._ignore)

    def _close(self, entry: str, normalized: str) -> bool:
        return entry == normalized or (
            bool(self.max_distance) and _hamming(entry, normalized) <= self.max_distance
        )

    def ignored(self, normalized: str) -> str | None:
        """The ignore entry a read matches, or ``None``."""
        if not normalized:
            return None
        return next(
            (plate for entry, plate in self._ignore if self._close(entry, normalized)), None
        )

    def match(self, normalized: str) -> list[HotlistHit]:
        """Return every hot list entry within ``max_distance`` of ``normalized``."""
        if not normalized:
            return []
        return [
            HotlistHit(hotlist=name, plate=plate, normalized=entry, note=note)
            for entry, name, plate, note in self._entries
            if self._close(entry, normalized)
        ]


def parse_hotlists(raw: object) -> HotlistFile:
    """Build a :class:`HotlistFile` from a parsed mapping; malformed entries are skipped."""
    if not isinstance(raw, dict):
        return HotlistFile([], [])
    ignore_raw = raw.get("ignore", [])
    ignore = [str(p) for p in ignore_raw] if isinstance(ignore_raw, list) else []
    if not isinstance(ignore_raw, list):
        log.warning("hot list 'ignore' must be a list of plates")
    lists: list[Hotlist] = []
    for entry in raw.get("lists", raw.get("hotlists", [])) or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("plates"), list):
            log.warning("hot list entry skipped, needs name and plates")
            continue
        lists.append(
            Hotlist(
                name=str(entry.get("name", "unnamed")),
                plates=[str(p) for p in entry["plates"]],
                note=str(entry.get("note", "")),
            )
        )
    return HotlistFile(lists, ignore)


def load_hotlists(path: Path) -> HotlistFile:
    """Parse a hot list file.

    The file holds ``lists``, each with ``name``, ``plates`` and an optional
    ``note``, and ``ignore``, a plain list of plates. Malformed entries are
    skipped with a warning rather than taking the agent down.

    Args:
        path: YAML file.

    Returns:
        The lists and ignore entries found; empty if the file is missing or unreadable.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return HotlistFile([], [])
    except OSError, yaml.YAMLError:
        log.exception("hot list file unreadable", extra={"path": str(path)})
        return HotlistFile([], [])
    return parse_hotlists(raw)


class HotlistWatcher:
    """Serve a matcher for a hot list file, reloading when the file changes.

    Args:
        path: Hot list YAML file.
        max_distance: Passed to :class:`HotlistMatcher`.
    """

    def __init__(self, path: Path, max_distance: int = 0) -> None:
        self.path = path
        self._max_distance = max_distance
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._loaded = False
        self._local = HotlistFile([], [])
        self._remote = HotlistFile([], [])
        self._matcher = HotlistMatcher([], max_distance)
        self._reload_if_changed()

    def set_remote(self, data: dict[str, object]) -> None:
        """Merge hot lists and ignore entries decided in the API's UI.

        Args:
            data: ``{"hotlists": [{"name", "plates", "note"}], "ignore": [...]}``.
        """
        remote = parse_hotlists(data)
        with self._lock:
            if remote == self._remote:
                return
            self._remote = remote
            self._rebuild()
            log.info(
                "plate rules from api applied",
                extra={"lists": len(remote.lists), "ignored": len(remote.ignore)},
            )

    def _rebuild(self) -> None:
        self._matcher = HotlistMatcher(
            [*self._local.lists, *self._remote.lists],
            self._max_distance,
            [*self._local.ignore, *self._remote.ignore],
        )

    def _reload_if_changed(self) -> None:
        try:
            mtime: float | None = self.path.stat().st_mtime
        except FileNotFoundError:
            mtime = None
        # A missing file has no mtime, so None must count as unchanged once
        # loaded; otherwise every matcher() call reloads and logs.
        if self._loaded and mtime == self._mtime:
            return
        self._local = load_hotlists(self.path)
        self._rebuild()
        self._mtime = mtime
        self._loaded = True
        log.info(
            "hot lists loaded",
            extra={
                "path": str(self.path),
                "lists": len(self._local.lists),
                "plates": len(self._matcher),
                "ignored": self._matcher.ignored_count,
            },
        )

    def matcher(self) -> HotlistMatcher:
        """The current matcher, reloaded first if the file changed."""
        with self._lock:
            self._reload_if_changed()
            return self._matcher
