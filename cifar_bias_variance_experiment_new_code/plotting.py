"""Matplotlib-only plots for the CIFAR-100 bias-variance experiment."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CONDITION_LABELS = {
    "no_sd": "No SD",
    "sd_per_sample": "SD per sample",
    "sd_per_batch": "SD per batch",
}


def _label(condition: str) -> str:
    return CONDITION_LABELS.get(condition, condition)


def _save_current(fig, output_dir: str, name: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    png = os.path.join(output_dir, f"{name}.png")
    pdf = os.path.join(output_dir, f"{name}.pdf")
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {png}")


def _history_frame(output_dir: str) -> pd.DataFrame:
    rows = []
    pattern = os.path.join(output_dir, "outputs", "histories", "*", "seed_*", "history.csv")
    for path in glob.glob(pattern):
        parts = path.split(os.sep)
        condition = parts[-3]
        seed_text = parts[-2].replace("seed_", "")
        df = pd.read_csv(path)
        df["condition"] = condition
        df["seed"] = int(seed_text)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _plot_history_metric(histories: pd.DataFrame, plots_dir: str, metric: str, ylabel: str, title: str, name: str) -> None:
    if histories.empty or metric not in histories.columns:
        print(f"WARNING: Cannot plot {name}; no history metric {metric} found.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition, group in histories.groupby("condition"):
        pivot = group.pivot_table(index="epoch", columns="seed", values=metric, aggfunc="mean").sort_index()
        mean = pivot.mean(axis=1, skipna=True)
        std = pivot.std(axis=1, skipna=True)
        ax.plot(mean.index, mean.values, label=_label(condition), linewidth=2)
        if pivot.shape[1] > 1:
            ax.fill_between(mean.index, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    _save_current(fig, plots_dir, name)


def _read_aggregate(output_dir: str) -> pd.DataFrame:
    path = os.path.join(output_dir, "aggregate", "bias_variance_by_epoch.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def _plot_aggregate_metric(df: pd.DataFrame, plots_dir: str, metric: str, ylabel: str, title: str, name: str) -> None:
    if df.empty or metric not in df.columns:
        print(f"WARNING: Cannot plot {name}; aggregate metric {metric} missing.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition, group in df.groupby("condition"):
        group = group.sort_values("epoch")
        ax.plot(group["epoch"], group[metric], marker="o", markersize=3, linewidth=2, label=_label(condition))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    _save_current(fig, plots_dir, name)


def _plot_brier_components(df: pd.DataFrame, plots_dir: str) -> None:
    if df.empty:
        print("WARNING: Cannot plot brier components; aggregate data missing.")
        return
    conditions = list(df["condition"].drop_duplicates())
    fig, axes = plt.subplots(1, len(conditions), figsize=(7 * max(1, len(conditions)), 5), squeeze=False)
    for ax, condition in zip(axes.ravel(), conditions):
        group = df[df["condition"] == condition].sort_values("epoch")
        for metric, label in [("brier", "Brier"), ("bias2_proxy", "Bias² proxy"), ("variance", "Variance")]:
            ax.plot(group["epoch"], group[metric], marker="o", markersize=3, linewidth=2, label=label)
        ax.set_title(_label(condition))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Brier component")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Brier bias-variance decomposition by epoch", y=1.02)
    _save_current(fig, plots_dir, "brier_bias_variance_by_epoch")


def _plot_final_bar(df: pd.DataFrame, plots_dir: str) -> None:
    if df.empty:
        print("WARNING: Cannot plot final barplot; aggregate data missing.")
        return
    final = df.loc[df.groupby("condition")["epoch"].idxmax()].sort_values("condition")
    labels = []
    values = []
    colors = []
    for _, row in final.iterrows():
        labels.extend([f"{_label(row['condition'])}\nBias²", f"{_label(row['condition'])}\nVariance"])
        values.extend([row["bias2_proxy"], row["variance"]])
        colors.extend(["#4C78A8", "#F58518"])
    fig, ax = plt.subplots(figsize=(max(7, len(values) * 1.3), 5))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Component value")
    ax.set_title("Final epoch empirical Brier components")
    ax.grid(axis="y", alpha=0.3)
    _save_current(fig, plots_dir, "final_bias_variance_barplot")


def _gradient_frames(output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    block_rows = []
    summary_rows = []
    for path in glob.glob(os.path.join(output_dir, "gradient_logs", "*", "seed_*", "gradient_by_block.csv")):
        if os.path.getsize(path) > 0:
            block_rows.append(pd.read_csv(path))
    for path in glob.glob(os.path.join(output_dir, "gradient_logs", "*", "seed_*", "gradient_summary.csv")):
        if os.path.getsize(path) > 0:
            summary_rows.append(pd.read_csv(path))
    block_df = pd.concat(block_rows, ignore_index=True) if block_rows else pd.DataFrame()
    summary_df = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    return block_df, summary_df


def _plot_gradient_final(block_df: pd.DataFrame, plots_dir: str) -> None:
    if block_df.empty:
        print("WARNING: Cannot plot gradient_profile_final; no gradient_by_block logs found.")
        return
    final_epochs = block_df.groupby("condition")["epoch"].transform("max")
    final = block_df[block_df["epoch"] == final_epochs]
    averaged = final.groupby(["condition", "block_index"], as_index=False)["param_grad_norm"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    for condition, group in averaged.groupby("condition"):
        group = group.sort_values("block_index")
        ax.plot(group["block_index"], group["param_grad_norm"], marker="o", markersize=3, linewidth=2, label=_label(condition))
    ax.set_xlabel("Residual block index")
    ax.set_ylabel("Parameter gradient L2 norm")
    ax.set_title("Final logged gradient profile")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_current(fig, plots_dir, "gradient_profile_final")


def _plot_gradient_selected(block_df: pd.DataFrame, histories: pd.DataFrame, plots_dir: str) -> None:
    if block_df.empty:
        print("WARNING: Cannot plot gradient_profile_selected_epochs; no gradient_by_block logs found.")
        return
    final_epoch = int(histories["epoch"].max()) if not histories.empty and "epoch" in histories else int(block_df["epoch"].max())
    candidates = [1, 10, 50, 100, final_epoch]
    available = sorted(set(int(e) for e in block_df["epoch"].unique()))
    selected = []
    for candidate in candidates:
        valid = [epoch for epoch in available if epoch <= candidate]
        if valid:
            selected.append(max(valid))
    selected = sorted(set(selected))
    fig, axes = plt.subplots(1, len(selected), figsize=(5 * max(1, len(selected)), 4.5), squeeze=False)
    for ax, epoch in zip(axes.ravel(), selected):
        subset = block_df[block_df["epoch"] == epoch]
        averaged = subset.groupby(["condition", "block_index"], as_index=False)["param_grad_norm"].mean()
        for condition, group in averaged.groupby("condition"):
            group = group.sort_values("block_index")
            ax.plot(group["block_index"], group["param_grad_norm"], marker="o", markersize=2, linewidth=1.5, label=_label(condition))
        ax.set_title(f"Epoch {epoch}")
        ax.set_xlabel("Block index")
        ax.set_ylabel("Grad norm")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Gradient profile at selected epochs", y=1.02)
    _save_current(fig, plots_dir, "gradient_profile_selected_epochs")


def _plot_early_late(summary_df: pd.DataFrame, plots_dir: str) -> None:
    if summary_df.empty:
        print("WARNING: Cannot plot early_to_late_grad_ratio_by_epoch; no gradient_summary logs found.")
        return
    averaged = summary_df.groupby(["condition", "seed", "epoch"], as_index=False)["early_to_late_grad_ratio"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition, group in averaged.groupby("condition"):
        pivot = group.pivot_table(index="epoch", columns="seed", values="early_to_late_grad_ratio", aggfunc="mean")
        mean = pivot.mean(axis=1, skipna=True)
        std = pivot.std(axis=1, skipna=True)
        ax.plot(mean.index, mean.values, marker="o", markersize=3, linewidth=2, label=_label(condition))
        if pivot.shape[1] > 1:
            ax.fill_between(mean.index, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Early / late gradient norm ratio")
    ax.set_title("Early-to-late gradient ratio by epoch")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_current(fig, plots_dir, "early_to_late_grad_ratio_by_epoch")


def generate_all_plots(output_dir: str) -> None:
    """Generate all requested PNG/PDF plots under output_dir/plots."""
    plots_dir = os.path.join(output_dir, "plots")
    histories = _history_frame(output_dir)
    aggregate = _read_aggregate(output_dir)

    _plot_history_metric(histories, plots_dir, "val_accuracy", "Validation accuracy", "Validation accuracy by epoch", "val_accuracy_by_epoch")
    _plot_history_metric(histories, plots_dir, "val_loss", "Validation loss / NLL", "Validation loss by epoch", "val_loss_by_epoch")
    _plot_brier_components(aggregate, plots_dir)
    _plot_aggregate_metric(aggregate, plots_dir, "variance", "Empirical variance", "Variance comparison by epoch", "variance_comparison_by_epoch")
    _plot_aggregate_metric(aggregate, plots_dir, "bias2_proxy", "Bias² proxy", "Bias² proxy comparison by epoch", "bias2_comparison_by_epoch")
    _plot_aggregate_metric(aggregate, plots_dir, "ensemble_gain", "Ensemble gain", "Ensemble accuracy gain by epoch", "ensemble_gain_by_epoch")
    _plot_final_bar(aggregate, plots_dir)
    _plot_aggregate_metric(
        aggregate,
        plots_dir,
        "pairwise_vote_disagreement",
        "Pairwise vote disagreement",
        "Pairwise disagreement by epoch",
        "pairwise_disagreement_by_epoch",
    )
    _plot_aggregate_metric(aggregate, plots_dir, "ece", "ECE", "Calibration ECE by epoch", "calibration_ece_by_epoch")

    block_df, summary_df = _gradient_frames(output_dir)
    _plot_gradient_final(block_df, plots_dir)
    _plot_gradient_selected(block_df, histories, plots_dir)
    _plot_early_late(summary_df, plots_dir)
