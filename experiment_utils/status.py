"""Run status and DONE marker helpers."""

from __future__ import annotations

import csv
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpoints import validate_checkpoint_file
from .io import atomic_write_json, atomic_write_text
from .metrics import metrics_are_finite

VALID_STATES = {
    "pending",
    "running",
    "interrupted",
    "failed",
    "training_complete",
    "test_complete",
    "archived",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_status(
    run_dir: str | Path,
    *,
    state: str,
    current_epoch: int | None = None,
    total_epochs: int | None = None,
    global_step: int | None = None,
    interruption_reason: str | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    best_epoch: int | None = None,
    best_validation: dict[str, Any] | None = None,
    test_complete: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    if state not in VALID_STATES:
        raise ValueError(f"invalid status state: {state}")
    path = Path(run_dir) / "status.json"
    payload: dict[str, Any] = {
        "state": state,
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "global_step": global_step,
        "last_update_time": utc_now_iso(),
        "interruption_reason": interruption_reason,
        "error_type": error_type,
        "error_message": error_message,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "best_epoch": best_epoch,
        "best_validation_metrics": best_validation or {},
        "test_complete": bool(test_complete) if test_complete is not None else False,
    }
    if extra:
        payload.update(extra)
    return atomic_write_json(path, payload)


def mark_done_if_valid(run_dir: str | Path, *, require_last: bool = True) -> Path:
    """Create DONE only after required active result artifacts validate."""
    run_path = Path(run_dir)
    required = ["metrics.csv", "status.json", "run_config.json", "best_model.pth"]
    if require_last:
        required.append("last_model.pth")
    missing = [name for name in required if not (run_path / name).exists()]
    if missing:
        raise FileNotFoundError(f"cannot mark DONE; missing files: {missing}")
    if not metrics_are_finite(run_path / "metrics.csv"):
        raise ValueError("cannot mark DONE; metrics.csv contains NaN/Inf values")
    with open(run_path / "metrics.csv", newline="", encoding="utf-8") as handle:
        test_rows = [row for row in csv.DictReader(handle) if row.get("record_type") == "test"]
    if len(test_rows) != 1:
        raise ValueError(f"cannot mark DONE; metrics.csv must contain exactly one test row, found {len(test_rows)}")
    status = json.loads((run_path / "status.json").read_text(encoding="utf-8"))
    if status.get("state") not in {"test_complete", "archived"} or status.get("test_complete") is not True:
        raise ValueError("cannot mark DONE; status.json does not confirm completed test evaluation")
    validate_checkpoint_file(run_path / "best_model.pth", full=True)
    if require_last:
        last = validate_checkpoint_file(run_path / "last_model.pth", require_optimizer_state=True, full=True)
        total_epochs = status.get("total_epochs")
        if total_epochs is not None and int(last.get("completed_epoch", -1)) < int(total_epochs):
            raise ValueError("cannot mark DONE; last_model.pth does not represent all requested training epochs")
    done_path = run_path / "DONE"
    return atomic_write_text(done_path, f"DONE {utc_now_iso()}\n")
