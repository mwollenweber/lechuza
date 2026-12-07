"""Parked cars kept on disk, so a restart does not report each one again.

One small SQLite file per camera at ``<data_dir>/alpr/<camera_id>/parked.db``
holds what :class:`vision.parking.ParkedRegistry` knows. A connection is
opened per call: the store is built on the main thread and used on the
ALPR worker's, and it is written only when a track ends.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from vision.parking import ParkedCar

SCHEMA = """
CREATE TABLE IF NOT EXISTS parked_car (
    normalized TEXT NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL
)
"""


class ParkedCarStore:
    """Read and write one camera's parked cars.

    Args:
        path: The SQLite file; created with its directory on first use.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.execute(SCHEMA)
        return conn

    def load(self) -> list[ParkedCar]:
        """Every parked car saved, oldest first.

        Raises:
            sqlite3.Error: The file cannot be read as a database.
            OSError: The directory cannot be created.
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT normalized, x, y, first_seen, last_seen FROM parked_car ORDER BY first_seen"
            ).fetchall()
        return [ParkedCar(text, (x, y), first, last) for text, x, y, first, last in rows]

    def save(self, cars: Iterable[ParkedCar]) -> None:
        """Replace what is saved with ``cars``, in one transaction.

        Raises:
            sqlite3.Error: The write failed; what was saved before is kept.
            OSError: The directory cannot be created.
        """
        rows = [(c.normalized, c.center[0], c.center[1], c.first_seen, c.last_seen) for c in cars]
        with closing(self._connect()) as conn:
            # Closing without a commit rolls back, so a failure keeps the old rows.
            conn.execute("DELETE FROM parked_car")
            conn.executemany("INSERT INTO parked_car VALUES (?, ?, ?, ?, ?)", rows)
            conn.commit()
