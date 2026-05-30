"""Bias-variance, ensemble, calibration, and disagreement analysis utilities."""

from __future__ import annotations

import glob
import os
import re
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd


_EPOCH_RE = re.compile(r"epoch_(\d+)_probs\.npz$")
_SEED_RE = re.compile(r"seed_(\d+)$")
_EPS = 1e-12


def _one_hot(targets: np.ndarray, class_count: int) -> np.ndarray:
    y = np.zeros((targets.shape[0], class_count), dtype=np.float32)
    y[np.arange(targets.shape[0]), targets.astype(np.int64)] = 1.0
    return y


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute expected calibration error for a probability matrix."""
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == targets).astype(np.float32)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for bin_idx in range(n_bins):
        low, high = edges[bin_idx], edges[bin_idx + 1]
        if bin_idx == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        if np.any(mask):
            ece += float(mask.mean() * abs(correct[mask].mean() - confidences[mask].mean()))
    return float(ece)


def brier_bias_variance_decomposition(probs: np.ndarray, targets: np.ndarray, class_count: int | None = None) -> dict[str, float]:
    """Return Brier risk, empirical bias proxy, variance, and residual.

    Args:
        probs: Array with shape [num_seeds, num_examples, num_classes].
        targets: Integer labels with shape [num_examples].
        class_count: Number of classes. Inferred from probs when omitted.
    """
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    if probs.ndim != 3:
        raise ValueError("probs must have shape [num_seeds, num_examples, num_classes].")
    class_count = int(class_count or probs.shape[-1])
    y = _one_hot(targets, class_count)
    mean_p = probs.mean(axis=0)
    brier = np.mean(np.sum((probs - y[None, :, :]) ** 2, axis=2))
    bias2_proxy = np.mean(np.sum((mean_p - y) ** 2, axis=1))
    variance = np.mean(np.sum((probs - mean_p[None, :, :]) ** 2, axis=2))
    residual = brier - bias2_proxy - variance
    return {
        "brier": float(brier),
        "bias2_proxy": float(bias2_proxy),
        "variance": float(variance),
        "residual": float(residual),
    }


def compute_ensemble_metrics(probs: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Compute single-model and ensemble accuracy/NLL/confidence/entropy/ECE."""
    probs = np.asarray(probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    mean_p = probs.mean(axis=0)
    target_index = targets[None, :, None]
    true_probs = np.take_along_axis(probs, target_index, axis=2).squeeze(axis=2)
    mean_true_probs = mean_p[np.arange(targets.shape[0]), targets]
    single_accs = (probs.argmax(axis=2) == targets[None, :]).mean(axis=1)
    single_nlls = -np.log(np.clip(true_probs, _EPS, 1.0)).mean(axis=1)
    confidence = probs.max(axis=2).mean()
    entropy = (-probs * np.log(np.clip(probs, _EPS, 1.0))).sum(axis=2).mean()
    return {
        "mean_single_acc": float(single_accs.mean()),
        "ensemble_acc": float((mean_p.argmax(axis=1) == targets).mean()),
        "ensemble_gain": float((mean_p.argmax(axis=1) == targets).mean() - single_accs.mean()),
        "mean_single_nll": float(single_nlls.mean()),
        "ensemble_nll": float(-np.log(np.clip(mean_true_probs, _EPS, 1.0)).mean()),
        "mean_confidence": float(confidence),
        "mean_entropy": float(entropy),
        "ece": compute_ece(mean_p, targets),
    }


def compute_pairwise_disagreement(probs: np.ndarray, targets: np.ndarray | None = None) -> float:
    """Average pairwise top-1 vote disagreement across independently trained models."""
    del targets
    probs = np.asarray(probs, dtype=np.float32)
    if probs.shape[0] < 2:
        return float("nan")
    votes = probs.argmax(axis=2)
    values = [(votes[i] != votes[j]).mean() for i, j in combinations(range(probs.shape[0]), 2)]
    return float(np.mean(values))


def compute_pairwise_kl(probs: np.ndarray) -> float:
    """Average symmetric pairwise KL divergence between model predictions."""
    probs = np.clip(np.asarray(probs, dtype=np.float32), _EPS, 1.0)
    if probs.shape[0] < 2:
        return float("nan")
    values = []
    for i, j in combinations(range(probs.shape[0]), 2):
        p, q = probs[i], probs[j]
        kl_pq = np.sum(p * (np.log(p) - np.log(q)), axis=1)
        kl_qp = np.sum(q * (np.log(q) - np.log(p)), axis=1)
        values.append(0.5 * (kl_pq + kl_qp).mean())
    return float(np.mean(values))


def compute_pairwise_cosine_distance(probs: np.ndarray) -> float:
    """Average pairwise cosine distance between probability vectors."""
    probs = np.asarray(probs, dtype=np.float32)
    if probs.shape[0] < 2:
        return float("nan")
    values = []
    norms = np.linalg.norm(probs, axis=2)
    for i, j in combinations(range(probs.shape[0]), 2):
        dot = np.sum(probs[i] * probs[j], axis=1)
        denom = np.clip(norms[i] * norms[j], _EPS, None)
        values.append((1.0 - dot / denom).mean())
    return float(np.mean(values))


def _discover_epochs(condition_dir: str) -> list[int]:
    epochs: set[int] = set()
    for path in glob.glob(os.path.join(condition_dir, "seed_*", "epoch_*_probs.npz")):
        match = _EPOCH_RE.search(os.path.basename(path))
        if match:
            epochs.add(int(match.group(1)))
    return sorted(epochs)


def _seed_from_dir(path: str) -> int:
    match = _SEED_RE.search(os.path.basename(path.rstrip(os.sep)))
    if not match:
        raise ValueError(f"Could not parse seed from {path}")
    return int(match.group(1))


def load_prob_runs(predictions_root: str, condition: str, epoch: int) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Load probability files for one condition and epoch.

    Returns probs [num_seeds, num_examples, num_classes], targets, seeds, class_count.
    Target ordering is verified across all loaded seeds.
    """
    condition_dir = os.path.join(predictions_root, condition)
    paths = sorted(glob.glob(os.path.join(condition_dir, "seed_*", f"epoch_{epoch:03d}_probs.npz")))
    if not paths:
        raise FileNotFoundError(f"No probability files found for condition={condition!r}, epoch={epoch} under {condition_dir}")

    probs_list = []
    targets_ref = None
    seeds = []
    class_count = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            probs = np.asarray(data["probs"], dtype=np.float32)
            targets = np.asarray(data["targets"], dtype=np.int64)
            file_class_count = int(data["class_count"]) if "class_count" in data.files else probs.shape[1]
            seed = int(data["seed"]) if "seed" in data.files else _seed_from_dir(os.path.dirname(path))
        if targets_ref is None:
            targets_ref = targets
            class_count = file_class_count
        elif not np.array_equal(targets_ref, targets):
            raise ValueError(f"Target ordering mismatch for {path}; validation loader must use shuffle=False.")
        if probs.shape[0] != targets_ref.shape[0]:
            raise ValueError(f"Probability/target length mismatch in {path}.")
        probs_list.append(probs)
        seeds.append(seed)
    return np.stack(probs_list, axis=0), targets_ref, seeds, int(class_count or probs_list[0].shape[1])


def aggregate_condition_epoch_metrics(
    predictions_root: str,
    conditions: Iterable[str] | None = None,
    residual_tolerance: float = 1e-4,
) -> pd.DataFrame:
    """Aggregate all saved probability files by condition and epoch."""
    if conditions is None:
        conditions = [name for name in sorted(os.listdir(predictions_root)) if os.path.isdir(os.path.join(predictions_root, name))]
    rows: list[dict[str, float | int | str]] = []
    for condition in conditions:
        condition_dir = os.path.join(predictions_root, condition)
        if not os.path.isdir(condition_dir):
            print(f"WARNING: Missing predictions for condition {condition}: {condition_dir}")
            continue
        for epoch in _discover_epochs(condition_dir):
            probs, targets, seeds, class_count = load_prob_runs(predictions_root, condition, epoch)
            decomposition = brier_bias_variance_decomposition(probs, targets, class_count)
            if abs(decomposition["residual"]) > residual_tolerance:
                print(
                    "WARNING: Brier decomposition residual exceeds tolerance "
                    f"for condition={condition}, epoch={epoch}: {decomposition['residual']:.6g}"
                )
            ensemble = compute_ensemble_metrics(probs, targets)
            rows.append(
                {
                    "condition": condition,
                    "epoch": int(epoch),
                    "num_seeds": int(len(seeds)),
                    **decomposition,
                    **ensemble,
                    "pairwise_vote_disagreement": compute_pairwise_disagreement(probs, targets),
                    "pairwise_kl": compute_pairwise_kl(probs),
                    "pairwise_cosine_distance": compute_pairwise_cosine_distance(probs),
                }
            )
    return pd.DataFrame(rows).sort_values(["condition", "epoch"]).reset_index(drop=True)


def save_aggregate_outputs(output_dir: str, conditions: Iterable[str] | None = None) -> pd.DataFrame:
    """Aggregate predictions and save the requested CSV files."""
    predictions_root = os.path.join(output_dir, "outputs", "predictions")
    aggregate_dir = os.path.join(output_dir, "aggregate")
    os.makedirs(aggregate_dir, exist_ok=True)
    df = aggregate_condition_epoch_metrics(predictions_root, conditions=conditions)
    main_path = os.path.join(aggregate_dir, "bias_variance_by_epoch.csv")
    for filename in ["bias_variance_by_epoch.csv", "final_bias_variance_summary.csv", "ensemble_metrics_by_epoch.csv", "disagreement_by_epoch.csv"]:
        existing_path = os.path.join(aggregate_dir, filename)
        if os.path.exists(existing_path):
            print(f"WARNING: Overwriting aggregate summary file: {existing_path}")
    df.to_csv(main_path, index=False)

    if df.empty:
        final_df = df.copy()
    else:
        final_df = df.loc[df.groupby("condition")["epoch"].idxmax()].sort_values("condition")
    final_df.to_csv(os.path.join(aggregate_dir, "final_bias_variance_summary.csv"), index=False)

    ensemble_cols = [
        "condition",
        "epoch",
        "num_seeds",
        "mean_single_acc",
        "ensemble_acc",
        "ensemble_gain",
        "mean_single_nll",
        "ensemble_nll",
        "mean_confidence",
        "mean_entropy",
        "ece",
    ]
    df[[col for col in ensemble_cols if col in df.columns]].to_csv(
        os.path.join(aggregate_dir, "ensemble_metrics_by_epoch.csv"), index=False
    )

    disagreement_cols = ["condition", "epoch", "num_seeds", "pairwise_vote_disagreement", "pairwise_kl", "pairwise_cosine_distance"]
    df[[col for col in disagreement_cols if col in df.columns]].to_csv(
        os.path.join(aggregate_dir, "disagreement_by_epoch.csv"), index=False
    )
    print(f"Aggregate metrics saved: {main_path}")
    return df
