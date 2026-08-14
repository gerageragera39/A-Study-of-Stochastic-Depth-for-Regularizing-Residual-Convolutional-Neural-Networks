from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.aggregate_results import (
    build_run_level,
    build_summary,
    discover_runs,
    validate_done_run,
)


def _write_run(root: Path, dataset: str, batch: int, condition: str, seed: int, *, top1: float = 60.0, top5: str = "") -> Path:
    pipeline = "bottleneck" if dataset != "cifar100" else "cifar"
    arch = "resnet101" if dataset != "cifar100" else "resnet110"
    run_dir = root / pipeline / dataset / arch / f"batch_{batch}" / condition / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "DONE").write_text("done\n", encoding="utf-8")
    (run_dir / "best_model.pth").write_bytes(b"placeholder")
    (run_dir / "last_model.pth").write_bytes(b"placeholder")
    (run_dir / "run_config.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"state": "test_complete", "test_complete": True}), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "record_type": "epoch",
                "epoch": 1,
                "train_top1": 50.0 + seed,
                "val_top1": 55.0 + seed,
                "val_loss": 2.0,
                "best_epoch": 1,
                "best_val_top1": 55.0 + seed,
                "best_val_loss": 2.0,
                "seed": seed,
                "condition": condition,
                "dataset": dataset,
                "architecture": arch,
                "depth": 101 if dataset != "cifar100" else 110,
                "batch_size": batch,
                "precision": "fp32",
            },
            {
                "record_type": "test",
                "epoch": 1,
                "test_loss": 1.5,
                "test_top1": top1,
                "test_top5": top5,
                "cumulative_training_time_seconds": 10.0,
                "samples_per_second": 2.0,
                "best_epoch": 1,
                "best_val_top1": 55.0 + seed,
                "best_val_loss": 2.0,
                "seed": seed,
                "condition": condition,
                "dataset": dataset,
                "architecture": arch,
                "depth": 101 if dataset != "cifar100" else 110,
                "batch_size": batch,
                "precision": "fp32",
            },
        ]
    ).to_csv(run_dir / "metrics.csv", index=False)
    return run_dir


def test_validate_done_run_accepts_google4_empty_top5(tmp_path) -> None:
    run_dir = _write_run(tmp_path, "google4", 256, "no_sd", 1, top1=75.0, top5="")

    ok, reason, state = validate_done_run(run_dir)

    assert ok is True
    assert reason == "ok"
    assert state == "test_complete"


def test_aggregation_summary_uses_test_top1_mean_and_sample_std(tmp_path) -> None:
    _write_run(tmp_path, "oxford102", 256, "no_sd", 1, top1=60.0, top5=90.0)
    _write_run(tmp_path, "oxford102", 256, "no_sd", 2, top1=62.0, top5=92.0)
    args = type("Args", (), {"results_dir": str(tmp_path), "dataset": "oxford102", "batch_size": [256], "conditions": ["no_sd"], "seeds": [1, 2]})()
    records = discover_runs(args)

    run_level = build_run_level([record for record in records if record.done_valid])
    summary = build_summary(run_level, records)
    row = summary.iloc[0]

    assert row["completed_seeds"] == 2
    assert row["expected_seeds"] == 2
    assert row["final_test_top1_mean"] == 61.0
    assert round(row["final_test_top1_std"], 6) == round(2 ** 0.5, 6)


def test_aggregation_require_complete_fails_on_missing_seed(tmp_path) -> None:
    _write_run(tmp_path, "google4", 256, "no_sd", 1, top1=70.0)
    _write_run(tmp_path, "google4", 256, "no_sd", 2, top1=72.0)
    _write_run(tmp_path, "google4", 256, "sd_per_sample", 1, top1=73.0)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/aggregate_results.py",
            "--dataset",
            "google4",
            "--results-dir",
            str(tmp_path),
            "--batch-size",
            "256",
            "--conditions",
            "no_sd",
            "sd_per_sample",
            "--seeds",
            "1",
            "2",
            "--require-complete",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
    )

    assert result.returncode == 2
    assert "incomplete run" in result.stderr
    missing = pd.read_csv(tmp_path / "aggregate" / "google4" / "missing_runs.csv")
    assert set(missing["condition"]) == {"sd_per_sample"}
    assert set(missing["seed"]) == {2}
