#!/usr/bin/env python3
"""Aggregate completed stochastic-depth runs for one dataset.

The script validates completed run directories, aggregates validation/test
performance and wall-clock training times over seeds, writes thesis-oriented
CSV/LaTeX tables, and creates a two-panel loss/accuracy figure.
"""

from __future__ import annotations

import argparse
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
except Exception:  # pragma: no cover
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
    "dropout": "Residual Dropout",
}
DATASET_LABELS = {
    "cifar100": "CIFAR-100",
    "caltech256": "Caltech-256",
    "google4": "Google Scraped Image Dataset",
    "oxford102": "Oxford Flowers-102",
    "stanford120": "Stanford Dogs",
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
    parser = argparse.ArgumentParser(
        description="Aggregate completed runs for one dataset."
    )
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--batch-size",
        type=int,
        action="append",
        help="Batch-size filter; repeat to include multiple batch sizes.",
    )
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--require-complete", action="store_true")
    group.add_argument("--allow-partial", action="store_true")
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
    required = [
        "DONE",
        "metrics.csv",
        "run_config.json",
        "status.json",
        "best_model.pth",
        "last_model.pth",
    ]
    missing = [name for name in required if not (run_dir / name).exists()]
    status = _read_json(run_dir / "status.json") if (run_dir / "status.json").exists() else {}
    state = status.get("state")
    if missing:
        return False, "missing:" + ",".join(missing), state
    if state not in {"test_complete", "archived"} and not status.get(
        "test_completed", status.get("test_complete", False)
    ):
        return False, f"status_not_test_complete:{state}", state
    if metrics_are_finite is not None and not metrics_are_finite(
        run_dir / "metrics.csv"
    ):
        return False, "non_finite_metrics", state
    try:
        metrics = pd.read_csv(run_dir / "metrics.csv")
    except Exception as exc:
        return False, f"metrics_unreadable:{type(exc).__name__}", state
    if metrics.empty or "record_type" not in metrics.columns:
        return False, "metrics_missing_record_type", state
    if metrics[metrics["record_type"] == "test"].empty:
        return False, "missing_test_row", state
    if metrics[metrics["record_type"] == "epoch"].empty:
        return False, "missing_epoch_rows", state
    for column in [item for item in NUMERIC_METRIC_COLUMNS if item in metrics.columns]:
        values = metrics[column].dropna().tolist()
        if not all(_is_finite_or_empty(value) for value in values):
            return False, f"non_finite_metrics:{column}", state
    return True, "ok", state


def run_dir_for(
    results_dir: Path,
    dataset: str,
    batch_size: int,
    condition: str,
    seed: int,
) -> tuple[str, str, int, Path]:
    pipeline, architecture, depth = DATASETS[dataset]
    run_dir = (
        results_dir
        / pipeline
        / dataset
        / architecture
        / f"batch_{batch_size}"
        / condition
        / f"seed_{seed}"
    )
    return pipeline, architecture, depth, run_dir


def discover_runs(args: argparse.Namespace) -> list[RunRecord]:
    results_dir = Path(args.results_dir)
    pipeline, architecture, depth = DATASETS[args.dataset]
    dataset_root = results_dir / pipeline / args.dataset / architecture

    if args.batch_size:
        batches = sorted(set(args.batch_size))
    elif dataset_root.exists():
        batches = sorted(
            int(path.name.split("_", 1)[1])
            for path in dataset_root.glob("batch_*")
            if path.name.split("_", 1)[-1].isdigit()
        )
    else:
        batches = []

    conditions = list(args.conditions or CONDITIONS)
    records: list[RunRecord] = []
    for batch in batches:
        for condition in conditions:
            condition_dir = dataset_root / f"batch_{batch}" / condition
            if args.seeds:
                seeds = sorted(set(args.seeds))
            elif condition_dir.exists():
                seeds = sorted(
                    int(path.name.split("_", 1)[1])
                    for path in condition_dir.glob("seed_*")
                    if path.name.split("_", 1)[-1].isdigit()
                )
            else:
                seeds = []
            for seed in seeds:
                _, _, _, run_dir = run_dir_for(
                    results_dir, args.dataset, batch, condition, seed
                )
                valid, reason, state = validate_done_run(run_dir)
                records.append(
                    RunRecord(
                        pipeline,
                        args.dataset,
                        architecture,
                        depth,
                        batch,
                        condition,
                        seed,
                        run_dir,
                        valid,
                        reason,
                        state,
                    )
                )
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
    rows = df[df["record_type"] == "test"]
    if rows.empty:
        raise ValueError("metrics.csv has no test row")
    return rows.iloc[-1]


def _epoch_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = df[df["record_type"] == "epoch"].copy()
    if "epoch" in rows.columns:
        rows["epoch"] = pd.to_numeric(rows["epoch"], errors="coerce")
        rows = rows.sort_values("epoch")
    return rows


def _best_epoch_value(df: pd.DataFrame, column: str) -> float:
    epoch_rows = _epoch_rows(df)
    if column in epoch_rows.columns and not epoch_rows[column].dropna().empty:
        return float(epoch_rows[column].dropna().iloc[-1])
    if column == "best_epoch" and {"val_top1", "val_loss", "epoch"}.issubset(
        epoch_rows.columns
    ):
        selected = epoch_rows.sort_values(
            ["val_top1", "val_loss", "epoch"],
            ascending=[False, True, True],
        ).iloc[0]
        return float(selected["epoch"])
    return float("nan")


def _run_total_training_time(df: pd.DataFrame) -> float:
    """Return the total measured epoch time, excluding final test evaluation."""
    epoch_rows = _epoch_rows(df)
    if epoch_rows.empty:
        return float("nan")

    if "epoch_time_seconds" in epoch_rows.columns:
        values = pd.to_numeric(
            epoch_rows["epoch_time_seconds"], errors="coerce"
        ).dropna()
        if not values.empty:
            return float(values.sum())

    if "cumulative_training_time_seconds" in epoch_rows.columns:
        values = pd.to_numeric(
            epoch_rows["cumulative_training_time_seconds"], errors="coerce"
        ).dropna()
        if not values.empty:
            return float(values.iloc[-1])

    return float("nan")


def _run_epoch_time_mean(df: pd.DataFrame) -> float:
    epoch_rows = _epoch_rows(df)
    if "epoch_time_seconds" not in epoch_rows.columns:
        return float("nan")
    values = pd.to_numeric(epoch_rows["epoch_time_seconds"], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else float("nan")


def _run_epoch_time_median(df: pd.DataFrame) -> float:
    epoch_rows = _epoch_rows(df)
    if "epoch_time_seconds" not in epoch_rows.columns:
        return float("nan")
    values = pd.to_numeric(epoch_rows["epoch_time_seconds"], errors="coerce").dropna()
    return float(values.median()) if not values.empty else float("nan")


def _run_samples_per_second_mean(df: pd.DataFrame) -> float:
    epoch_rows = _epoch_rows(df)
    if "samples_per_second" not in epoch_rows.columns:
        return float("nan")
    values = pd.to_numeric(epoch_rows["samples_per_second"], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else float("nan")


def _mean(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def _std(values: Iterable[float]) -> float:
    arr = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    return float(arr.std(ddof=1)) if arr.size >= 2 else float("nan")


def write_missing(records: list[RunRecord], out_dir: Path) -> pd.DataFrame:
    columns = [
        "pipeline",
        "dataset",
        "architecture",
        "depth",
        "batch_size",
        "condition",
        "seed",
        "run_dir",
        "done_valid",
        "status_state",
        "reason",
    ]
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
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(out_dir / "missing_runs.csv", index=False)
    return df


def check_seed_sets(records: list[RunRecord], require_complete: bool) -> list[str]:
    problems: list[str] = []
    for batch in sorted({r.batch_size for r in records}):
        by_condition = {
            condition: {
                r.seed
                for r in records
                if r.batch_size == batch
                and r.condition == condition
                and r.done_valid
            }
            for condition in sorted(
                {r.condition for r in records if r.batch_size == batch}
            )
        }
        if by_condition:
            reference_condition, reference_seeds = next(iter(by_condition.items()))
            for condition, seeds in by_condition.items():
                if seeds != reference_seeds:
                    problems.append(
                        f"batch {batch}: completed seeds differ between "
                        f"{reference_condition}={sorted(reference_seeds)} and "
                        f"{condition}={sorted(seeds)}"
                    )
    if require_complete:
        problems.extend(
            f"incomplete run: batch={r.batch_size} condition={r.condition} "
            f"seed={r.seed} reason={r.reason}"
            for r in records
            if not r.done_valid
        )
    return problems


def build_run_level(completed: list[RunRecord]) -> pd.DataFrame:
    rows: list[dict] = []
    for record in completed:
        df = read_metrics(record)
        test = _last_test_row(df)
        rows.append(
            {
                "pipeline": record.pipeline,
                "dataset": record.dataset,
                "architecture": record.architecture,
                "depth": record.depth,
                "batch_size": record.batch_size,
                "condition": record.condition,
                "condition_label": CONDITION_LABELS.get(
                    record.condition, record.condition
                ),
                "seed": record.seed,
                "best_epoch": _best_epoch_value(df, "best_epoch"),
                "best_val_top1": _best_epoch_value(df, "best_val_top1"),
                "best_val_loss": _best_epoch_value(df, "best_val_loss"),
                "final_test_top1": float(test.get("test_top1", float("nan"))),
                "final_test_top5": float(test.get("test_top5", float("nan"))),
                "final_test_loss": float(test.get("test_loss", float("nan"))),
                "total_training_time_seconds": _run_total_training_time(df),
                "mean_epoch_time_seconds": _run_epoch_time_mean(df),
                "median_epoch_time_seconds": _run_epoch_time_median(df),
                "mean_samples_per_second": _run_samples_per_second_mean(df),
            }
        )
    return pd.DataFrame(rows)


def build_summary(run_level: pd.DataFrame, expected: list[RunRecord]) -> pd.DataFrame:
    rows: list[dict] = []
    groups = sorted(
        {
            (
                r.pipeline,
                r.dataset,
                r.architecture,
                r.depth,
                r.batch_size,
                r.condition,
            )
            for r in expected
        }
    )
    for pipeline, dataset, architecture, depth, batch_size, condition in groups:
        expected_records = [
            r
            for r in expected
            if (
                r.pipeline,
                r.dataset,
                r.architecture,
                r.depth,
                r.batch_size,
                r.condition,
            )
            == (pipeline, dataset, architecture, depth, batch_size, condition)
        ]
        group = run_level[
            (run_level["pipeline"] == pipeline)
            & (run_level["dataset"] == dataset)
            & (run_level["architecture"] == architecture)
            & (run_level["depth"] == depth)
            & (run_level["batch_size"] == batch_size)
            & (run_level["condition"] == condition)
        ] if not run_level.empty else pd.DataFrame()
        row = {
            "pipeline": pipeline,
            "dataset": dataset,
            "architecture": architecture,
            "depth": depth,
            "batch_size": batch_size,
            "condition": condition,
            "condition_label": CONDITION_LABELS.get(condition, condition),
            "completed_seeds": int(len(group)),
            "expected_seeds": int(len(expected_records)),
            "completion": "complete"
            if len(group) == len(expected_records)
            else "INCOMPLETE",
            "seeds": " ".join(str(int(seed)) for seed in group.get("seed", [])),
        }
        for metric in [
            "final_test_top1",
            "final_test_top5",
            "final_test_loss",
            "best_epoch",
            "best_val_top1",
            "best_val_loss",
            "total_training_time_seconds",
            "mean_epoch_time_seconds",
            "median_epoch_time_seconds",
            "mean_samples_per_second",
        ]:
            values = pd.to_numeric(group.get(metric, pd.Series(dtype=float)), errors="coerce").dropna().tolist()
            row[f"{metric}_mean"] = _mean(values)
            row[f"{metric}_std"] = _std(values)
        rows.append(row)
    return pd.DataFrame(rows)


def build_accuracy_table(summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "batch_size",
        "condition",
        "condition_label",
        "completed_seeds",
        "best_val_top1_mean",
        "best_val_top1_std",
        "final_test_top1_mean",
        "final_test_top1_std",
        "final_test_top5_mean",
        "final_test_top5_std",
    ]
    available = [column for column in columns if column in summary.columns]
    table = summary[available].copy()
    order = {condition: index for index, condition in enumerate(CONDITIONS)}
    table["_order"] = table["condition"].map(order)
    return table.sort_values(["batch_size", "_order"]).drop(columns="_order")


def build_timing_table(summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "batch_size",
        "condition",
        "condition_label",
        "completed_seeds",
        "total_training_time_seconds_mean",
        "total_training_time_seconds_std",
        "mean_epoch_time_seconds_mean",
        "mean_epoch_time_seconds_std",
        "median_epoch_time_seconds_mean",
        "median_epoch_time_seconds_std",
        "mean_samples_per_second_mean",
        "mean_samples_per_second_std",
    ]
    available = [column for column in columns if column in summary.columns]
    table = summary[available].copy()
    table["wall_clock_reduction_vs_no_sd_percent"] = float("nan")
    for batch in sorted(table["batch_size"].dropna().unique()):
        baseline = table[
            (table["batch_size"] == batch) & (table["condition"] == "no_sd")
        ]
        if baseline.empty:
            continue
        baseline_time = float(
            baseline.iloc[0]["total_training_time_seconds_mean"]
        )
        if not math.isfinite(baseline_time) or baseline_time <= 0:
            continue
        mask = table["batch_size"] == batch
        table.loc[mask, "wall_clock_reduction_vs_no_sd_percent"] = (
            100.0
            * (
                baseline_time
                - table.loc[mask, "total_training_time_seconds_mean"]
            )
            / baseline_time
        )
    order = {condition: index for index, condition in enumerate(CONDITIONS)}
    table["_order"] = table["condition"].map(order)
    return table.sort_values(["batch_size", "_order"]).drop(columns="_order")


def build_curves(completed: list[RunRecord]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for record in completed:
        epochs = _epoch_rows(read_metrics(record))
        if not epochs.empty:
            frames.append(epochs)
    if not frames:
        return pd.DataFrame()
    all_epochs = pd.concat(frames, ignore_index=True)
    group_cols = [
        "pipeline",
        "dataset",
        "architecture",
        "depth",
        "batch_size",
        "condition",
        "epoch",
    ]
    value_cols = [
        column
        for column in [
            "train_top1",
            "val_top1",
            "train_loss",
            "val_loss",
            "samples_per_second",
            "epoch_time_seconds",
        ]
        if column in all_epochs.columns
    ]
    rows: list[dict] = []
    for keys, group in all_epochs.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n"] = int(group["seed"].nunique())
        for column in value_cols:
            values = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy(dtype=float)
            row[f"{column}_mean"] = float(values.mean()) if values.size else float("nan")
            row[f"{column}_std"] = (
                float(values.std(ddof=1)) if values.size >= 2 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)


def _plot_metric(
    axis,
    sub: pd.DataFrame,
    metric_pairs: list[tuple[str, str]],
    ylabel: str,
) -> None:
    for condition in CONDITIONS:
        cond = sub[sub["condition"] == condition]
        if cond.empty:
            continue
        x = cond["epoch"].astype(float).to_numpy()
        for metric, line_style in metric_pairs:
            mean_column = f"{metric}_mean"
            std_column = f"{metric}_std"
            if mean_column not in cond.columns:
                continue
            y = cond[mean_column].astype(float).to_numpy()
            split_name = "Train" if metric.startswith("train_") else "Validation"
            label = f"{CONDITION_LABELS.get(condition, condition)} {split_name}"
            axis.plot(x, y, linestyle=line_style, label=label)
            if std_column in cond.columns:
                std = cond[std_column].astype(float).fillna(0.0).to_numpy()
                axis.fill_between(x, y - std, y + std, alpha=0.12)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="small", ncol=2)


def write_plot(curves: pd.DataFrame, out_dir: Path) -> None:
    required = {"train_loss_mean", "val_loss_mean", "train_top1_mean", "val_top1_mean"}
    if curves.empty or not required.issubset(curves.columns):
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: matplotlib unavailable, skipping plot: {exc}", file=sys.stderr)
        return

    batches = sorted(curves["batch_size"].dropna().unique())
    if not batches:
        return
    fig, axes = plt.subplots(
        len(batches),
        2,
        figsize=(15, 5 * len(batches)),
        squeeze=False,
    )
    for row_index, batch in enumerate(batches):
        sub = curves[curves["batch_size"] == batch]
        loss_axis = axes[row_index, 0]
        accuracy_axis = axes[row_index, 1]
        _plot_metric(
            loss_axis,
            sub,
            [("train_loss", "--"), ("val_loss", "-")],
            "Cross-entropy loss",
        )
        _plot_metric(
            accuracy_axis,
            sub,
            [("train_top1", "--"), ("val_top1", "-")],
            r"Top-1 accuracy (\%)",
        )
        loss_axis.set_title(f"Loss, batch size {int(batch)}")
        accuracy_axis.set_title(f"Accuracy, batch size {int(batch)}")
    fig.tight_layout()
    fig.savefig(out_dir / "train_val_loss_accuracy_mean_std.png", dpi=160)
    plt.close(fig)


def _format_mean_std(mean: object, std: object, decimals: int = 2) -> str:
    if pd.isna(mean):
        return "--"
    if pd.isna(std):
        return f"{float(mean):.{decimals}f}"
    return f"{float(mean):.{decimals}f} $\\pm$ {float(std):.{decimals}f}"


def _latex_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("_", r"\_")


def write_latex_tables(
    dataset: str,
    accuracy_table: pd.DataFrame,
    timing_table: pd.DataFrame,
    out_dir: Path,
) -> None:
    dataset_label = DATASET_LABELS.get(dataset, dataset)
    lines: list[str] = []
    for batch in sorted(accuracy_table["batch_size"].dropna().unique()):
        accuracy = accuracy_table[accuracy_table["batch_size"] == batch]
        timing = timing_table[timing_table["batch_size"] == batch]
        lines.extend(
            [
                r"\begin{table}[!htbp]",
                r"\centering",
                f"\\caption{{Validation and test top-1 accuracy on {_latex_escape(dataset_label)} with batch size {int(batch)}.}}",
                r"\begin{tabular}{lcc}",
                r"\toprule",
                r"\textbf{Model} & \textbf{Best Val Top-1 (\%)} & \textbf{Test Top-1 (\%)} \\",
                r"\midrule",
            ]
        )
        for _, row in accuracy.iterrows():
            lines.append(
                f"{_latex_escape(str(row['condition_label']))} & "
                f"{_format_mean_std(row.get('best_val_top1_mean'), row.get('best_val_top1_std'))} & "
                f"{_format_mean_std(row.get('final_test_top1_mean'), row.get('final_test_top1_std'))} \\\\"
            )
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                "",
                r"\begin{table}[!htbp]",
                r"\centering",
                f"\\caption{{Aggregated training time on {_latex_escape(dataset_label)} with batch size {int(batch)}.}}",
                r"\begin{tabular}{lccc}",
                r"\toprule",
                r"\textbf{Model} & \textbf{Mean Epoch Time (s)} & \textbf{Total Time (s)} & \textbf{Reduction vs. No SD (\%)} \\",
                r"\midrule",
            ]
        )
        for _, row in timing.iterrows():
            reduction = row.get("wall_clock_reduction_vs_no_sd_percent")
            reduction_text = "--" if pd.isna(reduction) else f"{float(reduction):.2f}"
            lines.append(
                f"{_latex_escape(str(row['condition_label']))} & "
                f"{_format_mean_std(row.get('mean_epoch_time_seconds_mean'), row.get('mean_epoch_time_seconds_std'))} & "
                f"{_format_mean_std(row.get('total_training_time_seconds_mean'), row.get('total_training_time_seconds_std'), 1)} & "
                f"{reduction_text} \\\\"
            )
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                "",
            ]
        )
    (out_dir / "thesis_tables.tex").write_text("\n".join(lines), encoding="utf-8")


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
            print(
                "ERROR: --require-complete requested but runs are incomplete or seed sets differ.",
                file=sys.stderr,
            )
            return 2

    completed = [record for record in records if record.done_valid]
    if not completed:
        print("WARNING: no valid DONE runs found.", file=sys.stderr)

    run_level = build_run_level(completed)
    run_level.to_csv(out_dir / "run_level_results.csv", index=False)

    summary = build_summary(run_level, records)
    summary.to_csv(out_dir / "summary.csv", index=False)

    accuracy_table = build_accuracy_table(summary)
    accuracy_table.to_csv(out_dir / "accuracy_table.csv", index=False)

    timing_table = build_timing_table(summary)
    timing_table.to_csv(out_dir / "timing_table.csv", index=False)

    curves = build_curves(completed)
    curves.to_csv(out_dir / "curves_mean_std.csv", index=False)
    write_plot(curves, out_dir)
    write_latex_tables(args.dataset, accuracy_table, timing_table, out_dir)

    print(f"Wrote {out_dir / 'summary.csv'}")
    print(f"Wrote {out_dir / 'accuracy_table.csv'}")
    print(f"Wrote {out_dir / 'timing_table.csv'}")
    print(f"Wrote {out_dir / 'thesis_tables.tex'}")
    print(f"Wrote {out_dir / 'curves_mean_std.csv'}")
    print(f"Wrote {out_dir / 'train_val_loss_accuracy_mean_std.png'}")
    print(f"Wrote {out_dir / 'missing_runs.csv'} ({len(missing)} missing/incomplete)")
    print(f"Completed runs included: {len(completed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
