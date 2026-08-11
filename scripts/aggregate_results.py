#!/usr/bin/env python3
"""Aggregate one dataset of stochastic-depth accuracy runs.

This script is intentionally separate from training jobs. It reads completed
atomic run directories, validates DONE/metrics/status, writes dataset-local
aggregate tables, and creates train/validation mean±std curves.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from experiment_utils.metrics import metrics_are_finite
except Exception:  # pragma: no cover - script can still validate directly.
    metrics_are_finite = None

CONDITIONS = ("no_sd", "sd_per_batch", "sd_per_sample", "dropout")
DATASETS = {
    "cifar100": ("cifar", "resnet110", 110),
    "caltech256": ("bottleneck", "resnet101", 101),
    "google4": ("bottleneck", "resnet101", 101),
    "oxford102": ("bottleneck", "resnet101", 101),
    "stanford120": ("bottleneck", "resnet101", 101),
}
CONDITION_LABELS = {
    "no_sd": "No SD",
    "sd_per_batch": "SD Per-Batch",
    "sd_per_sample": "SD Per-Sample",
    "dropout": "Dropout",
}
NUMERIC_METRIC_COLUMNS = [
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
    "best_val_top1",
    "best_val_loss",
]


@dataclass(frozen=True)
class RunRecord:
    pipeline: str
    dataset: str
    architecture: str
    depth: int
    batch_size: int
    condition: str
    seed: int
    run_dir: Path
    done_valid: bool
    reason: str
    status_state: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate completed runs for one dataset.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS), help="Dataset to aggregate.")
    parser.add_argument("--results-dir", default="results", help="Root results directory.")
    parser.add_argument("--batch-size", type=int, action="append", help="Batch size filter; repeat to include multiple.")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, help="Condition filter.")
    parser.add_argument("--seeds", nargs="+", type=int, help="Expected seed list.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--require-complete", action="store_true", help="Fail if any expected run is missing/incomplete or condition seed sets differ.")
    group.add_argument("--allow-partial", action="store_true", help="Write aggregates for available completed runs and mark incomplete groups.")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _is_finite_or_empty(value: object) -> bool:
    if value is None or value == "":
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return math.isfinite(number)


def validate_done_run(run_dir: Path) -> tuple[bool, str, str | None]:
    required = ["DONE", "metrics.csv", "run_config.json", "status.json", "best_model.pth", "last_model.pth"]
    missing = [name for name in required if not (run_dir / name).exists()]
    status = _read_json(run_dir / "status.json") if (run_dir / "status.json").exists() else {}
    state = status.get("state")
    if missing:
        return False, "missing:" + ",".join(missing), state
    if state not in {"test_complete", "archived"} and not status.get("test_completed", False):
        return False, f"status_not_test_complete:{state}", state
    if metrics_are_finite is not None and not metrics_are_finite(run_dir / "metrics.csv"):
        return False, "non_finite_metrics", state
    try:
        metrics = pd.read_csv(run_dir / "metrics.csv")
    except Exception as exc:
        return False, f"metrics_unreadable:{type(exc).__name__}", state
    if metrics.empty or "record_type" not in metrics.columns:
        return False, "metrics_missing_record_type", state
    if metrics[metrics["record_type"] == "test"].empty:
        return False, "missing_test_row", state
    for column in [item for item in NUMERIC_METRIC_COLUMNS if item in metrics.columns]:
        values = metrics[column].dropna().tolist()
        if not all(_is_finite_or_empty(value) for value in values):
            return False, f"non_finite_metrics:{column}", state
    return True, "ok", state


def run_dir_for(results_dir: Path, dataset: str, batch_size: int, condition: str, seed: int) -> tuple[str, str, int, Path]:
    pipeline, architecture, depth = DATASETS[dataset]
    return pipeline, architecture, depth, results_dir / pipeline / dataset / architecture / f"batch_{batch_size}" / condition / f"seed_{seed}"


def discover_runs(args: argparse.Namespace) -> list[RunRecord]:
    results_dir = Path(args.results_dir)
    pipeline, architecture, depth = DATASETS[args.dataset]
    dataset_root = results_dir / pipeline / args.dataset / architecture
    records: list[RunRecord] = []

    if args.batch_size and args.seeds:
        batches = args.batch_size
    elif dataset_root.exists():
        discovered = sorted(int(path.name.split("_", 1)[1]) for path in dataset_root.glob("batch_*") if path.name.split("_", 1)[-1].isdigit())
        batches = args.batch_size or discovered
    else:
        batches = args.batch_size or []

    conditions = args.conditions or list(CONDITIONS)
    if args.seeds:
        seed_map = {condition: list(args.seeds) for condition in conditions}
    else:
        seed_map: dict[str, list[int]] = {}
        for batch in batches:
            for condition in conditions:
                condition_dir = dataset_root / f"batch_{batch}" / condition
                seeds = sorted(int(path.name.split("_", 1)[1]) for path in condition_dir.glob("seed_*") if path.name.split("_", 1)[-1].isdigit()) if condition_dir.exists() else []
                seed_map.setdefault(condition, [])
                seed_map[condition] = sorted(set(seed_map[condition]).union(seeds))

    for batch in batches:
        for condition in conditions:
            for seed in seed_map.get(condition, []):
                _, _, _, run_dir = run_dir_for(results_dir, args.dataset, batch, condition, seed)
                done_valid, reason, state = validate_done_run(run_dir)
                records.append(RunRecord(pipeline, args.dataset, architecture, depth, batch, condition, seed, run_dir, done_valid, reason, state))
    return records


def read_metrics(record: RunRecord) -> pd.DataFrame:
    df = pd.read_csv(record.run_dir / "metrics.csv")
    for field, value in {
        "pipeline": record.pipeline,
        "dataset": record.dataset,
        "architecture": record.architecture,
        "depth": record.depth,
        "batch_size": record.batch_size,
        "condition": record.condition,
        "seed": record.seed,
    }.items():
        if field not in df.columns:
            df[field] = value
    return df


def _last_test_row(df: pd.DataFrame) -> pd.Series:
    test_rows = df[df["record_type"] == "test"]
    if test_rows.empty:
        raise ValueError("metrics.csv has no test row")
    return test_rows.iloc[-1]


def _best_epoch_value(df: pd.DataFrame, column: str) -> float:
    if column in df.columns and not df[column].dropna().empty:
        return float(df[column].dropna().iloc[-1])
    epoch_rows = df[df["record_type"] == "epoch"]
    if column == "best_epoch" and "val_top1" in epoch_rows.columns:
        return float(epoch_rows.sort_values(["val_top1", "val_loss", "epoch"], ascending=[False, True, True]).iloc[0]["epoch"])
    return float("nan")


def _mean(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def _std(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    return float(arr.std(ddof=1)) if arr.size >= 2 else float("nan")


def write_missing(records: list[RunRecord], out_dir: Path) -> pd.DataFrame:
    rows = [
        {
            "pipeline": r.pipeline,
            "dataset": r.dataset,
            "architecture": r.architecture,
            "depth": r.depth,
            "batch_size": r.batch_size,
            "condition": r.condition,
            "seed": r.seed,
            "run_dir": str(r.run_dir),
            "done_valid": r.done_valid,
            "status_state": r.status_state,
            "reason": r.reason,
        }
        for r in records
        if not r.done_valid
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["pipeline", "dataset", "architecture", "depth", "batch_size", "condition", "seed", "run_dir", "done_valid", "status_state", "reason"])
    df.to_csv(out_dir / "missing_runs.csv", index=False)
    return df


def check_seed_sets(records: list[RunRecord], require_complete: bool) -> list[str]:
    problems: list[str] = []
    batches = sorted({r.batch_size for r in records})
    for batch in batches:
        by_condition: dict[str, set[int]] = {}
        for condition in sorted({r.condition for r in records if r.batch_size == batch}):
            by_condition[condition] = {r.seed for r in records if r.batch_size == batch and r.condition == condition and r.done_valid}
        if not by_condition:
            continue
        reference_condition, reference_seeds = next(iter(by_condition.items()))
        for condition, seeds in by_condition.items():
            if seeds != reference_seeds:
                problems.append(
                    f"batch {batch}: completed seeds differ between {reference_condition}={sorted(reference_seeds)} and {condition}={sorted(seeds)}"
                )
    if require_complete:
        incomplete = [r for r in records if not r.done_valid]
        problems.extend(f"incomplete run: batch={r.batch_size} condition={r.condition} seed={r.seed} reason={r.reason}" for r in incomplete)
    return problems


def build_summary(completed: list[RunRecord], expected: list[RunRecord]) -> pd.DataFrame:
    completed_metrics = [(record, read_metrics(record)) for record in completed]
    rows = []
    groups = sorted({(r.pipeline, r.dataset, r.architecture, r.depth, r.batch_size, r.condition) for r in expected})
    for pipeline, dataset, architecture, depth, batch_size, condition in groups:
        expected_records = [r for r in expected if (r.pipeline, r.dataset, r.architecture, r.depth, r.batch_size, r.condition) == (pipeline, dataset, architecture, depth, batch_size, condition)]
        group_items = [(r, df) for r, df in completed_metrics if (r.pipeline, r.dataset, r.architecture, r.depth, r.batch_size, r.condition) == (pipeline, dataset, architecture, depth, batch_size, condition)]
        tests = [_last_test_row(df) for _, df in group_items]
        n = len(tests)
        expected_n = len(expected_records)
        row = {
            "pipeline": pipeline,
            "dataset": dataset,
            "architecture": architecture,
            "depth": depth,
            "batch_size": batch_size,
            "condition": condition,
            "condition_label": CONDITION_LABELS.get(condition, condition),
            "completed_seeds": n,
            "expected_seeds": expected_n,
            "completion": "complete" if n == expected_n else "INCOMPLETE",
            "seeds": " ".join(str(r.seed) for r, _ in group_items),
        }
        for metric, source_column in [
            ("final_test_top1", "test_top1"),
            ("final_test_top5", "test_top5"),
            ("final_test_loss", "test_loss"),
            ("training_time_seconds", "cumulative_training_time_seconds"),
            ("samples_per_second", "samples_per_second"),
        ]:
            values = [float(row_[source_column]) for row_ in tests if source_column in row_.index and pd.notna(row_[source_column])]
            row[f"{metric}_mean"] = _mean(values)
            row[f"{metric}_std"] = _std(values)
        best_epochs = []
        best_val_top1 = []
        best_val_loss = []
        for _, df in group_items:
            best_epochs.append(_best_epoch_value(df, "best_epoch"))
            best_val_top1.append(_best_epoch_value(df, "best_val_top1"))
            best_val_loss.append(_best_epoch_value(df, "best_val_loss"))
        for metric, values in [("best_epoch", best_epochs), ("best_val_top1", best_val_top1), ("best_val_loss", best_val_loss)]:
            row[f"{metric}_mean"] = _mean(values)
            row[f"{metric}_std"] = _std(values)
        rows.append(row)
    return pd.DataFrame(rows)


def build_curves(completed: list[RunRecord]) -> pd.DataFrame:
    frames = []
    for record in completed:
        df = read_metrics(record)
        epochs = df[df["record_type"] == "epoch"].copy()
        if epochs.empty:
            continue
        frames.append(epochs)
    if not frames:
        return pd.DataFrame()
    all_epochs = pd.concat(frames, ignore_index=True)
    group_cols = ["pipeline", "dataset", "architecture", "depth", "batch_size", "condition", "epoch"]
    value_cols = [col for col in ["train_top1", "val_top1", "train_loss", "val_loss", "samples_per_second", "epoch_time_seconds"] if col in all_epochs.columns]
    rows = []
    for keys, group in all_epochs.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n"] = int(group["seed"].nunique()) if "seed" in group.columns else int(len(group))
        for col in value_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna().to_numpy(dtype=float)
            row[f"{col}_mean"] = float(values.mean()) if values.size else float("nan")
            row[f"{col}_std"] = float(values.std(ddof=1)) if values.size >= 2 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols) if rows else pd.DataFrame()


def write_plot(curves: pd.DataFrame, out_dir: Path) -> None:
    if curves.empty or "val_top1_mean" not in curves.columns:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: matplotlib unavailable, skipping plot: {exc}", file=sys.stderr)
        return
    batches = sorted(curves["batch_size"].dropna().unique())
    if not batches:
        return
    fig, axes = plt.subplots(len(batches), 1, figsize=(10, 4 * len(batches)), squeeze=False)
    for axis, batch in zip(axes[:, 0], batches):
        sub = curves[curves["batch_size"] == batch]
        for condition in CONDITIONS:
            cond = sub[sub["condition"] == condition]
            if cond.empty:
                continue
            x = cond["epoch"].astype(float).to_numpy()
            for metric, style in [("train_top1", "--"), ("val_top1", "-")]:
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"
                if mean_col not in cond.columns:
                    continue
                y = cond[mean_col].astype(float).to_numpy()
                label = f"{CONDITION_LABELS.get(condition, condition)} {metric.replace('_top1', '')}"
                axis.plot(x, y, linestyle=style, label=label)
                if std_col in cond.columns:
                    std = cond[std_col].astype(float).fillna(0.0).to_numpy()
                    axis.fill_between(x, y - std, y + std, alpha=0.12)
        axis.set_title(f"Batch size {int(batch)}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Top-1 accuracy")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out_dir / "train_val_accuracy_mean_std.png", dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.results_dir) / "aggregate" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    records = discover_runs(args)
    missing = write_missing(records, out_dir)
    problems = check_seed_sets(records, args.require_complete)
    if problems:
        for problem in problems:
            print(f"WARNING: {problem}", file=sys.stderr)
        if args.require_complete:
            print("ERROR: --require-complete requested but expected runs are incomplete or mismatched.", file=sys.stderr)
            return 2
    completed = [record for record in records if record.done_valid]
    if not completed:
        print("WARNING: no valid DONE runs found; writing empty aggregate files.", file=sys.stderr)
    summary = build_summary(completed, records)
    summary.to_csv(out_dir / "summary.csv", index=False)
    curves = build_curves(completed)
    curves.to_csv(out_dir / "curves_mean_std.csv", index=False)
    write_plot(curves, out_dir)
    print(f"Wrote {out_dir / 'summary.csv'}")
    print(f"Wrote {out_dir / 'curves_mean_std.csv'}")
    print(f"Wrote {out_dir / 'missing_runs.csv'} ({len(missing)} missing/incomplete)")
    print(f"Completed runs included: {len(completed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
