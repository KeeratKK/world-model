"""Plain-file metrics logging, shared by every training script."""

from __future__ import annotations

import csv
from pathlib import Path


class CSVLogger:
    """Appends one row per call to a CSV file. The first row's keys become the header."""

    def __init__(self, path: Path):
        self.path, self.fields = Path(path), None

    def log(self, row: dict) -> None:
        new = self.fields is None
        if new:
            self.fields = list(row)
        with self.path.open("w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, self.fields)
            if new:
                w.writeheader()
            w.writerow(row)
