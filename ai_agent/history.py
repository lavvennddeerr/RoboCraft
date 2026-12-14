"""A local event log (SQLite) for the simulator page's "سجل الأحداث". For display only.

It keeps pulse readings, alerts, the wearer check and its answer, approval or refusal, recovery
and how each case ended. It never stores the location, keys, phone numbers, names, the ntfy topic
or the wearer's own words. Every method catches its own errors: if the database fails, the watch,
the detector and the agent keep working exactly as before; the log only shows the error.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HISTORY_PATH = Path(__file__).resolve().parents[1] / "logs" / "history.sqlite3"
KINDS = (
    "reading", "alert", "wearer_question", "wearer_answer", "approval", "recovery", "case_end",
)
MAX_ROWS = 20_000  # older rows are removed; a reading every 2 s is about 11 hours
DETAIL_MAX = 160


class EventLog:
    """path=None: switched off (tests and tools that must leave nothing behind)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.error: str | None = None
        self._lock = threading.Lock()
        self._ready = False

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def _connect(self) -> sqlite3.Connection:
        assert self.path is not None
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=2)
        if not self._ready:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " time TEXT NOT NULL, kind TEXT NOT NULL, hr_bpm REAL, detail TEXT NOT NULL)"
            )
            connection.commit()
            self._ready = True
        return connection

    def _fail(self, error: Exception) -> None:
        self.error = f"history log unavailable ({type(error).__name__})"

    def add(
        self, kind: str, detail: str = "", hr_bpm: float | None = None, time: datetime | None = None
    ) -> None:
        if not self.enabled or kind not in KINDS:
            return
        stamp = (time or datetime.now(timezone.utc)).isoformat()
        hr = round(float(hr_bpm), 1) if isinstance(hr_bpm, (int, float)) else None
        with self._lock:
            try:
                connection = self._connect()
                try:
                    connection.execute(
                        "INSERT INTO events (time, kind, hr_bpm, detail) VALUES (?, ?, ?, ?)",
                        (stamp, kind, hr, str(detail)[:DETAIL_MAX]),
                    )
                    connection.execute(
                        "DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?", (MAX_ROWS,)
                    )
                    connection.commit()
                finally:
                    connection.close()
                self.error = None
            except (sqlite3.Error, OSError, ValueError) as error:
                self._fail(error)

    def recent(self, limit: int = 50) -> dict[str, Any]:
        """The latest events except readings, plus the readings' count and the latest reading."""
        empty = {"enabled": self.enabled, "events": [], "readings": 0, "last_reading": None, "error": self.error}
        if not self.enabled:
            return empty
        with self._lock:
            try:
                connection = self._connect()
                try:
                    rows = connection.execute(
                        "SELECT time, kind, hr_bpm, detail FROM events WHERE kind != 'reading'"
                        " ORDER BY id DESC LIMIT ?", (int(limit),)
                    ).fetchall()
                    count = connection.execute(
                        "SELECT COUNT(*) FROM events WHERE kind = 'reading'"
                    ).fetchone()[0]
                    last = connection.execute(
                        "SELECT time, hr_bpm, detail FROM events WHERE kind = 'reading'"
                        " ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                finally:
                    connection.close()
            except (sqlite3.Error, OSError, ValueError) as error:
                self._fail(error)
                return {**empty, "error": self.error}
        return {
            "enabled": True,
            "events": [
                {"time": t, "kind": k, "hr_bpm": hr, "detail": d} for t, k, hr, d in rows
            ],
            "readings": count,
            "last_reading": (
                {"time": last[0], "hr_bpm": last[1], "detail": last[2]} if last else None
            ),
            "error": self.error,
        }

    def clear(self) -> dict[str, Any]:
        if self.enabled:
            with self._lock:
                try:
                    connection = self._connect()
                    try:
                        connection.execute("DELETE FROM events")
                        connection.commit()
                    finally:
                        connection.close()
                    self.error = None
                except (sqlite3.Error, OSError, ValueError) as error:
                    self._fail(error)
        return self.recent()
