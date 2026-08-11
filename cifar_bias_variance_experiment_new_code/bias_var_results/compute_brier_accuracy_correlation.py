#!/usr/bin/env python3
"""
Compute empirical correlation between validation Brier score and validation accuracy.

Expected experiment structure:

results_dir/
  outputs/
    histories/<condition>/seed_<seed>/history.csv
    predictions/<condition>/seed_<seed>/epoch_XXX_probs.npz
  aggregate/
    bias_variance_by_epoch.csv

Outputs:
  correlation_analysis/
    per_checkpoint_metrics.csv
    focused_correlation_summary.csv
    per_seed_training_trajectory_correlations.csv
    final_epoch_metrics.csv
    scatter_brier_vs_accuracy.png/.pdf
    scatter_quality_vs_accuracy.png/.pdf
    brier_accuracy_by_epoch.png/.pdf

Focused analyses reported in focused_correlation_summary.csv:
  1. mean_of_per_seed_training_trajectory_correlations
  2. epoch_demeaned_within_condition
  3. final_epoch_only_all_conditions

Important:
  This is supporting evidence only. Lower Brier does not mathematically
  guarantee higher top-1 accuracy.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


EPOCH_RE = re.compile(r"epoch_(\d+)_probs\.npz$")
SEED_RE = re.compile(r"seed_(\d+)$")
EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Focused correlation analysis between validation Brier score and validation accuracy."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Path to the experiment results directory.",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Comma-separated conditions, e.g. no_sd,sd_per_sample. Default: infer from outputs/predictions.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory. Default: <results-dir>/correlation_analysis.",
    )
    parser.add_argument(
        "--use-history-accuracy",
        action="store_true",
        help="Use val_accuracy from history.csv when available. Otherwise compute accuracy from saved probabilities.",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def seed_from_dir(path: Path) -> int:
    match = SEED_RE.search(path.name)
    if match is None:
        raise ValueError(f"Could not parse seed from {path}")
    return int(match.group(1))


def epoch_from_prob_path(path: Path) -> int:
    match = EPOCH_RE.search(path.name)
    if match is None:
        raise ValueError(f"Could not parse epoch from {path}")
    return int(match.group(1))


def one_hot(targets: np.ndarray, class_count: int) -> np.ndarray:
    y = np.zeros((targets.shape[0], class_count), dtype=np.float32)
    y[np.arange(targets.shape[0]), targets.astype(np.int64)] = 1.0
    return y


def compute_brier_and_acc_from_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        probs = np.asarray(data["probs"], dtype=np.float32)
        targets = np.asarray(data["targets"], dtype=np.int64)
        class_count = int(data["class_count"]) if "class_count" in data.files else probs.shape[1]
        seed = int(data["seed"]) if "seed" in data.files else seed_from_dir(path.parent)

    y = one_hot(targets, class_count)
    brier = float(np.mean(np.sum((probs - y) ** 2, axis=1)))
    acc = float(np.mean(probs.argmax(axis=1) == targets))

    true_probs = probs[np.arange(targets.shape[0]), targets]
    nll = float(-np.log(np.clip(true_probs, EPS, 1.0)).mean())
    confidence = float(probs.max(axis=1).mean())
    entropy = float((-probs * np.log(np.clip(probs, EPS, 1.0))).sum(axis=1).mean())

    return {
        "seed": seed,
        "epoch": epoch_from_prob_path(path),
        "brier": brier,
        "val_accuracy_from_probs": acc,
        "nll": nll,
        "confidence": confidence,
        "entropy": entropy,
    }


def load_history_accuracy(history_path: Path) -> pd.DataFrame | None:
    if not history_path.exists():
        return None

    hist = pd.read_csv(history_path)
    if "epoch" not in hist.columns:
        return None

    acc_col = None
    for candidate in ["val_accuracy", "val_acc", "test_accuracy", "test_acc"]:
        if candidate in hist.columns:
            acc_col = candidate
            break

    if acc_col is None:
        return None

    out = hist[["epoch", acc_col]].copy()
    out = out.rename(columns={acc_col: "val_accuracy_from_history"})
    out["epoch"] = out["epoch"].astype(int)
    return out


def infer_conditions(predictions_root: Path) -> list[str]:
    if not predictions_root.exists():
        raise FileNotFoundError(f"Predictions root not found: {predictions_root}")
    return sorted([p.name for p in predictions_root.iterdir() if p.is_dir()])


def collect_per_checkpoint_metrics(
    results_dir: Path,
    conditions: Iterable[str],
    use_history_accuracy: bool,
) -> pd.DataFrame:
    predictions_root = results_dir / "outputs" / "predictions"
    histories_root = results_dir / "outputs" / "histories"

    rows = []

    for condition in conditions:
        condition_dir = predictions_root / condition
        if not condition_dir.exists():
            print(f"WARNING: missing predictions for condition={condition}: {condition_dir}")
            continue

        seed_dirs = sorted([p for p in condition_dir.glob("seed_*") if p.is_dir()])
        if not seed_dirs:
            print(f"WARNING: no seed directories found under {condition_dir}")
            continue

        for seed_dir in seed_dirs:
            seed = seed_from_dir(seed_dir)
            prob_paths = sorted(seed_dir.glob("epoch_*_probs.npz"), key=epoch_from_prob_path)

            if not prob_paths:
                print(f"WARNING: no probability files in {seed_dir}")
                continue

            hist_acc = None
            if use_history_accuracy:
                hist_acc = load_history_accuracy(histories_root / condition / f"seed_{seed}" / "history.csv")

            seed_rows = []
            for prob_path in prob_paths:
                m = compute_brier_and_acc_from_npz(prob_path)
                m["condition"] = condition
                m["seed"] = seed
                seed_rows.append(m)

            seed_df = pd.DataFrame(seed_rows)

            if hist_acc is not None:
                seed_df = seed_df.merge(hist_acc, on="epoch", how="left")
                seed_df["val_accuracy"] = seed_df["val_accuracy_from_history"].fillna(
                    seed_df["val_accuracy_from_probs"]
                )
            else:
                seed_df["val_accuracy"] = seed_df["val_accuracy_from_probs"]

            rows.extend(seed_df.to_dict(orient="records"))

    if not rows:
        raise RuntimeError("No per-checkpoint metrics were collected.")

    df = pd.DataFrame(rows)
    df["condition"] = df["condition"].astype(str)
    df["seed"] = df["seed"].astype(int)
    df["epoch"] = df["epoch"].astype(int)
    df["brier"] = df["brier"].astype(float)
    df["val_accuracy"] = df["val_accuracy"].astype(float)
    df["brier_quality"] = -df["brier"]

    return df.sort_values(["condition", "seed", "epoch"]).reset_index(drop=True)


def corr_pair(df: pd.DataFrame, x: str, y: str) -> dict:
    data = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(data))
    if n < 2:
        return {"n": n, "pearson": float("nan"), "spearman": float("nan")}
    return {
        "n": n,
        "pearson": float(data[x].corr(data[y], method="pearson")),
        "spearman": float(data[x].corr(data[y], method="spearman")),
    }


def add_corr_rows(rows: list[dict], label: str, df: pd.DataFrame) -> None:
    r1 = corr_pair(df, "brier", "val_accuracy")
    rows.append({
        "analysis": label,
        "x": "brier",
        "y": "val_accuracy",
        **r1,
        "expected_sign": "negative",
        "interpretation": "Lower Brier should be associated with higher accuracy.",
    })

    r2 = corr_pair(df, "brier_quality", "val_accuracy")
    rows.append({
        "analysis": label,
        "x": "-brier",
        "y": "val_accuracy",
        **r2,
        "expected_sign": "positive",
        "interpretation": "Higher -Brier means better probabilistic predictions.",
    })


def make_focused_correlation_outputs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the focused correlation analysis used in the paper.

    The summary intentionally keeps only three analyses:
      1. final_epoch_only_all_conditions
      2. epoch_demeaned_within_condition
      3. mean_of_per_seed_training_trajectory_correlations

    We report correlations with -Brier, so positive values mean that
    lower Brier score is associated with higher validation accuracy.
    """
    rows: list[dict] = []

    # 1) Final checkpoint only: one final checkpoint per condition/seed run.
    # This avoids treating all epochs as independent observations.
    final_df = (
        df.sort_values(["condition", "seed", "epoch"])
        .groupby(["condition", "seed"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    final_corr = corr_pair(final_df, "brier_quality", "val_accuracy")
    rows.append({
        "analysis": "final_epoch_only_all_conditions",
        "x": "-brier",
        "y": "val_accuracy",
        **final_corr,
        "n_unit": "final checkpoints / training runs",
        "expected_sign": "positive",
        "interpretation": (
            "Final-checkpoint association across runs. This is useful as a direct end-of-training "
            "check, but n is usually small, so interpret it as supporting evidence rather than a "
            "standalone proof."
        ),
    })

    # 2) Conservative check: remove the shared epoch trend within each condition.
    # After this transformation, the correlation is between residuals:
    #   x = -(Brier - mean Brier for the same condition and epoch)
    #   y =  Accuracy - mean Accuracy for the same condition and epoch
    # This asks whether, at the same epoch and condition, runs/checkpoints with
    # relatively lower Brier also have relatively higher accuracy.
    tmp = df.copy()
    tmp["brier_demeaned"] = tmp["brier"] - tmp.groupby(["condition", "epoch"])["brier"].transform("mean")
    tmp["accuracy_demeaned"] = tmp["val_accuracy"] - tmp.groupby(["condition", "epoch"])["val_accuracy"].transform("mean")
    tmp["brier_quality_demeaned"] = -tmp["brier_demeaned"]

    demeaned_corr = corr_pair(tmp, "brier_quality_demeaned", "accuracy_demeaned")
    rows.append({
        "analysis": "epoch_demeaned_within_condition",
        "x": "-brier_demeaned",
        "y": "accuracy_demeaned",
        **demeaned_corr,
        "n_unit": "demeaned checkpoints",
        "expected_sign": "positive",
        "interpretation": (
            "More conservative than pooled all-epoch correlation: it removes the common "
            "condition-specific epoch trend and correlates residual Brier quality with residual "
            "accuracy. A positive value means that, within the same condition and epoch, "
            "relatively lower Brier is associated with relatively higher accuracy."
        ),
    })

    # 3) Main result: compute correlation along each individual training trajectory,
    # then aggregate correlations across condition/seed runs.
    per_seed_rows = []
    for (condition, seed), g in df.groupby(["condition", "seed"]):
        if len(g) < 2:
            continue
        r = corr_pair(g, "brier_quality", "val_accuracy")
        per_seed_rows.append({
            "condition": condition,
            "seed": int(seed),
            "n_checkpoints": r["n"],
            "pearson_corr_minus_brier_acc": r["pearson"],
            "spearman_corr_minus_brier_acc": r["spearman"],
        })

    per_seed_corr_df = pd.DataFrame(per_seed_rows)
    if not per_seed_corr_df.empty:
        pearson = per_seed_corr_df["pearson_corr_minus_brier_acc"].dropna()
        spearman = per_seed_corr_df["spearman_corr_minus_brier_acc"].dropna()
        rows.append({
            "analysis": "mean_of_per_seed_training_trajectory_correlations",
            "x": "-brier",
            "y": "val_accuracy",
            "n": int(len(per_seed_corr_df)),
            "pearson": float(pearson.mean()) if len(pearson) else float("nan"),
            "spearman": float(spearman.mean()) if len(spearman) else float("nan"),
            "n_unit": "training trajectories",
            "expected_sign": "positive",
            "pearson_median": float(pearson.median()) if len(pearson) else float("nan"),
            "spearman_median": float(spearman.median()) if len(spearman) else float("nan"),
            "pearson_q25": float(pearson.quantile(0.25)) if len(pearson) else float("nan"),
            "pearson_q75": float(pearson.quantile(0.75)) if len(pearson) else float("nan"),
            "spearman_q25": float(spearman.quantile(0.25)) if len(spearman) else float("nan"),
            "spearman_q75": float(spearman.quantile(0.75)) if len(spearman) else float("nan"),
            "pearson_min": float(pearson.min()) if len(pearson) else float("nan"),
            "pearson_max": float(pearson.max()) if len(pearson) else float("nan"),
            "spearman_min": float(spearman.min()) if len(spearman) else float("nan"),
            "spearman_max": float(spearman.max()) if len(spearman) else float("nan"),
            "positive_pearson_count": int((pearson > 0).sum()),
            "positive_spearman_count": int((spearman > 0).sum()),
            "interpretation": (
                "Primary analysis: correlations are computed separately within each condition/seed "
                "training trajectory and then averaged across trajectories. This avoids presenting "
                "all epochs as independent observations."
            ),
        })

    summary_df = pd.DataFrame(rows)
    return summary_df, per_seed_corr_df, final_df

def save_scatter(df: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    plt.figure(figsize=(7.0, 5.0))
    for condition, g in df.groupby("condition"):
        plt.scatter(g["brier"], g["val_accuracy"], s=18, alpha=0.65, label=condition)
    plt.xlabel("Validation Brier score (lower is better)")
    plt.ylabel("Validation accuracy")
    plt.title("Brier score vs validation accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "scatter_brier_vs_accuracy.png", dpi=dpi)
    plt.savefig(out_dir / "scatter_brier_vs_accuracy.pdf")
    plt.close()

    plt.figure(figsize=(7.0, 5.0))
    for condition, g in df.groupby("condition"):
        plt.scatter(-g["brier"], g["val_accuracy"], s=18, alpha=0.65, label=condition)
    plt.xlabel("-Validation Brier score (higher is better)")
    plt.ylabel("Validation accuracy")
    plt.title("Brier quality vs validation accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "scatter_quality_vs_accuracy.png", dpi=dpi)
    plt.savefig(out_dir / "scatter_quality_vs_accuracy.pdf")
    plt.close()


def save_epoch_plot(df: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    summary = (
        df.groupby(["condition", "epoch"], as_index=False)
        .agg(
            mean_brier=("brier", "mean"),
            mean_acc=("val_accuracy", "mean"),
            num_seeds=("seed", "nunique"),
        )
        .sort_values(["condition", "epoch"])
    )

    fig, ax1 = plt.subplots(figsize=(8.5, 5.2))
    ax2 = ax1.twinx()

    for condition, g in summary.groupby("condition"):
        ax1.plot(g["epoch"], g["mean_acc"], label=f"{condition} accuracy")
        ax2.plot(g["epoch"], g["mean_brier"], linestyle="--", label=f"{condition} Brier")

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation accuracy")
    ax2.set_ylabel("Validation Brier score")
    ax1.set_title("Validation accuracy and Brier score by epoch")
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "brier_accuracy_by_epoch.png", dpi=dpi)
    fig.savefig(out_dir / "brier_accuracy_by_epoch.pdf")
    plt.close(fig)


def _fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    return f"{float(value):.{digits}f}"


def print_human_summary(corr_df: pd.DataFrame) -> None:
    print("\nFOCUSED BRIER--ACCURACY CORRELATION SUMMARY")
    print("===========================================")
    print("All correlations use x=-Brier, so positive correlation means:")
    print("  lower Brier score is empirically associated with higher validation accuracy.")
    print("")

    for _, row in corr_df.iterrows():
        analysis = row["analysis"]
        x = row["x"]
        y = row["y"]
        n = int(row["n"]) if "n" in row and not pd.isna(row["n"]) else 0
        n_unit = row.get("n_unit", "observations")

        print(f"{analysis}")
        print(f"  x={x}, y={y}, n={n} ({n_unit})")
        print(f"  Pearson:  {_fmt(row.get('pearson'))}")
        print(f"  Spearman: {_fmt(row.get('spearman'))}")

        if analysis == "mean_of_per_seed_training_trajectory_correlations":
            print(f"  Median Pearson:  {_fmt(row.get('pearson_median'))}")
            print(f"  Median Spearman: {_fmt(row.get('spearman_median'))}")
            print(
                "  Spearman IQR: "
                f"[{_fmt(row.get('spearman_q25'))}, {_fmt(row.get('spearman_q75'))}]"
            )
            print(
                "  Spearman range: "
                f"[{_fmt(row.get('spearman_min'))}, {_fmt(row.get('spearman_max'))}]"
            )
            print(
                "  Positive Spearman trajectories: "
                f"{int(row.get('positive_spearman_count', 0))}/{n}"
            )

        print(f"  Interpretation: {row.get('interpretation', '')}")
        print("")

    print("Interpretation note:")
    print("  Lower Brier does not mathematically guarantee higher top-1 accuracy.")
    print("  These analyses check whether Brier and validation accuracy are empirically aligned")
    print("  in these runs/checkpoints. Use the per-seed trajectory correlation as the main")
    print("  supporting result; use epoch-demeaned and final-epoch correlations as additional checks.")

def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    predictions_root = results_dir / "outputs" / "predictions"

    if args.conditions is None:
        conditions = infer_conditions(predictions_root)
    else:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else results_dir / "correlation_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Results dir: {results_dir}")
    print(f"Conditions: {conditions}")
    print(f"Output dir: {out_dir}")

    df = collect_per_checkpoint_metrics(
        results_dir=results_dir,
        conditions=conditions,
        use_history_accuracy=args.use_history_accuracy,
    )

    metrics_path = out_dir / "per_checkpoint_metrics.csv"
    df.to_csv(metrics_path, index=False)

    corr_df, per_seed_corr_df, final_df = make_focused_correlation_outputs(df)

    corr_path = out_dir / "focused_correlation_summary.csv"
    per_seed_path = out_dir / "per_seed_training_trajectory_correlations.csv"
    final_path = out_dir / "final_epoch_metrics.csv"

    corr_df.to_csv(corr_path, index=False)
    per_seed_corr_df.to_csv(per_seed_path, index=False)
    final_df.to_csv(final_path, index=False)

    save_scatter(df, out_dir, args.dpi)
    save_epoch_plot(df, out_dir, args.dpi)

    print(f"\nSaved per-checkpoint metrics:              {metrics_path}")
    print(f"Saved focused correlation summary:         {corr_path}")
    print(f"Saved per-seed trajectory correlations:    {per_seed_path}")
    print(f"Saved final-epoch metrics:                 {final_path}")
    print(f"Saved plots under:                         {out_dir}")

    print_human_summary(corr_df)


if __name__ == "__main__":
    main()
