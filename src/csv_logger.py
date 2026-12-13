"""CSV logging for the training loop."""

from __future__ import annotations

import csv
import time
from pathlib import Path

from config import resolve_project_path

__all__ = ["CSVLogger"]


class CSVLogger:
    """Appends one row per checkpoint evaluation to ``<log_dir>/run_<id>.csv``."""

    COLUMNS = [
        "run_id",
        "epoch",
        "step",
        "loss",
        "cb0_loss",
        "acc",
        "cb0_acc",
        "val_loss",
        "val_cb0_loss",
        "val_acc",
        "val_cb0_acc",
        "gen_frames",
        "gen_eos",
        "gen_unique_cb0",
        "lr",
        "frames",
    ]

    def __init__(
        self,
        log_dir: str | Path = "logs",
        run_id: str | None = None,
    ):
        self.log_dir = resolve_project_path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.run_id = run_id if run_id is not None else str(int(time.time()))
        self.path = self.log_dir / f"run_{self.run_id}.csv"
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            with self.path.open("r", newline="", encoding="utf-8") as rf:
                header = next(csv.reader(rf), [])
            self.fieldnames = header if header else list(self.COLUMNS)
        else:
            self.fieldnames = list(self.COLUMNS)

        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)

        if not exists:
            self.writer.writeheader()
            self.file.flush()

        print(f"[csv] Logging to {self.path}")

    def log(self, epoch: int, step: int, **values: float | None) -> None:
        unknown = set(values) - set(self.COLUMNS)
        if unknown:
            raise ValueError(f"unknown log columns: {sorted(unknown)}")

        allowed = set(self.fieldnames)
        row = {column: "" for column in self.fieldnames}
        row["run_id"] = self.run_id
        row["epoch"] = epoch
        row["step"] = step
        row.update(
            {
                key: float(value)
                for key, value in values.items()
                if value is not None and key in allowed
            }
        )
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()
