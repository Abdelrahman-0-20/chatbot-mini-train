"""Phase 14 — incrementally-written metrics (CSV) — experiment tracking v0.

Writes one CSV row per logged event and keeps an in-memory history for the
checkpoint. Use whatever plotting tool you like on the CSV afterwards
(Phase 21 builds the analysis tooling around this file format).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

UTF8 = "utf-8"


class MetricsLogger:
    def __init__(self, path: str, meta: Optional[dict] = None):
        """Open (or create) a CSV at `path`; header = first row's keys."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "a", newline="", encoding=UTF8)
        self.writer = None
        self._fields: List[str] = []
        self._row_count = 0
        self.meta = meta or {}
        self._fresh = self.path.stat().st_size == 0
        if not self._fresh:
            # reuse the existing header so appended rows match (no drift)
            with open(self.path, encoding=UTF8) as fh:
                self._fields = next(csv.reader(fh))
        self.history: List[Dict[str, float]] = []

    def log(self, **row) -> None:
        row = {k: ("n/a" if v is None else v) for k, v in row.items()}
        if not self._fields:
            self._fields = list(row)
            self._fresh = True
        missing = set(row) - set(self._fields)
        if missing:
            raise ValueError(
                f"metrics row has columns {sorted(missing)} not in the log; "
                "create a fresh log file for schema changes (#Rule 4)."
            )
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=self._fields)
            if self._fresh:
                self.writer.writeheader()
                self._fresh = False
        self.writer.writerow(row)
        self.file.flush()
        self.history.append(dict(row))
        self._row_count += 1

    def summary_json(self) -> dict:
        """Compact summary for checkpoints / quick glance."""
        return {
            "path": str(self.path),
            "rows": self._row_count,
            "first": self.history[0] if self.history else None,
            "last": self.history[-1] if self.history else None,
            "meta": self.meta,
        }

    def close(self) -> None:
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_json(path: str, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding=UTF8)
    return p