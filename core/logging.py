"""Per-tick CSV logging + run summary JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class TickLogger:
    """Appends one row per tick. The header is fixed by the first row, and later rows must match."""

    def __init__(self, path: str | Path, flush_every: int = 100):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", newline="")
        self._w: csv.DictWriter | None = None
        self._n = 0
        self._flush_every = flush_every

    def log(self, row: dict[str, Any]) -> None:
        if self._w is None:
            self._w = csv.DictWriter(self._f, fieldnames=list(row))
            self._w.writeheader()
        self._w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        self._n += 1
        if self._n % self._flush_every == 0:
            self._f.flush()  # a CARLA crash mid-route shouldn't lose the whole log

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def write_summary(path: str | Path, summary: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(summary, indent=2, default=float))
