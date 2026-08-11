"""Structured metrics.csv helpers."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any, Iterable

METRICS_FIELDS = [
    "record_type",
    "epoch",
    "train_loss",
    "train_top1",
    "train_top5",
    "val_loss",
    "val_top1",
    "val_top5",
    "test_loss",
    "test_top1",
    "test_top5",
    "learning_rate",
    "epoch_time_seconds",
    "cumulative_training_time_seconds",
    "samples_per_second",
    "best_epoch",
    "best_val_top1",
    "best_val_loss",
    "seed",
    "condition",
    "dataset",
    "architecture",
    "depth",
    "batch_size",
    "precision",
]


def ensure_metrics_file(path: str | Path, fields: Iterable[str] = METRICS_FIELDS) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size == 0:
        with open(target, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            handle.flush()
            os.fsync(handle.fileno())
    return target


def append_metrics_row(path: str | Path, row: dict[str, Any], fields: Iterable[str] = METRICS_FIELDS) -> None:
    field_list = list(fields)
    ensure_metrics_file(path, field_list)
    serialized = {field: row.get(field, "") for field in field_list}
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_list)
        writer.writerow(serialized)
        handle.flush()
        os.fsync(handle.fileno())


def _finite_cell(value: str) -> bool:
    if value == "":
        return True
    try:
        numeric = float(value)
    except ValueError:
        return True
    return math.isfinite(numeric)


def metrics_are_finite(path: str | Path) -> bool:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return all(_finite_cell(value) for row in reader for value in row.values())


def last_cumulative_training_time(path: str | Path) -> float:
    """Return the last persisted epoch cumulative time for resume accounting."""
    target = Path(path)
    if not target.exists():
        return 0.0
    value = 0.0
    with open(target, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("record_type") != "epoch" or not row.get("cumulative_training_time_seconds"):
                continue
            candidate = float(row["cumulative_training_time_seconds"])
            if math.isfinite(candidate):
                value = candidate
    return value
