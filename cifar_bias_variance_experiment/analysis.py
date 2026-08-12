"""Bias-variance, ensemble, calibration, and disagreement analysis utilities."""

from __future__ import annotations

import glob
import json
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


def _seed_epoch_files(predictions_root: str, condition: str) -> dict[int, dict[int, str]]:
    result: dict[int, dict[int, str]] = {}
    condition_dir = os.path.join(predictions_root, condition)
    for seed_dir in sorted(glob.glob(os.path.join(condition_dir, "seed_*"))):
        if not os.path.isdir(seed_dir):
            continue
        seed = _seed_from_dir(seed_dir)
        epochs: dict[int, str] = {}
        for path in glob.glob(os.path.join(seed_dir, "epoch_*_probs.npz")):
            match = _EPOCH_RE.search(os.path.basename(path))
            if match:
                epochs[int(match.group(1))] = path
        result[seed] = epochs
    return result


def _common_epoch(predictions_root: str, conditions: Iterable[str], fixed_epoch: int | None) -> int:
    epoch_sets: list[set[int]] = []
    for condition in conditions:
        for epochs in _seed_epoch_files(predictions_root, condition).values():
            epoch_sets.append(set(epochs))
    if not epoch_sets:
        raise FileNotFoundError(f"No probability files found under {predictions_root}")
    common = set.intersection(*epoch_sets)
    if fixed_epoch is not None:
        if fixed_epoch not in common:
            raise ValueError(f"Fixed common epoch {fixed_epoch} is not available for every selected seed and condition.")
        return fixed_epoch
    if not common:
        raise ValueError("No common saved epoch exists across every selected seed and condition.")
    return max(common)


def _best_epoch_for_seed(output_dir: str, condition: str, seed: int) -> int:
    selection_path = os.path.join(output_dir, "outputs", "predictions", condition, f"seed_{seed}", "checkpoint_selection.json")
    if os.path.exists(selection_path):
        with open(selection_path, "r", encoding="utf-8") as stream:
            return int(json.load(stream)["best_validation_epoch"])
    history_path = os.path.join(output_dir, "outputs", "histories", condition, f"seed_{seed}", "history.csv")
    if not os.path.exists(history_path):
        raise FileNotFoundError(f"Best-validation selection metadata is missing for condition={condition}, seed={seed}")
    history = pd.read_csv(history_path)
    valid = history.dropna(subset=["val_accuracy"])
    if valid.empty:
        raise ValueError(f"No validation rows in {history_path}")
    best_value = valid["val_accuracy"].max()
    return int(valid.loc[valid["val_accuracy"] == best_value, "epoch"].min())


def _load_selected_prob_runs(
    output_dir: str,
    condition: str,
    evaluation_mode: str,
    common_epoch: int | None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], int]:
    predictions_root = os.path.join(output_dir, "outputs", "predictions")
    files = _seed_epoch_files(predictions_root, condition)
    probs_list: list[np.ndarray] = []
    targets_ref: np.ndarray | None = None
    seeds: list[int] = []
    epochs: list[int] = []
    class_count = 0
    for seed, available in sorted(files.items()):
        epoch = _best_epoch_for_seed(output_dir, condition, seed) if evaluation_mode == "per_seed_best" else int(common_epoch)
        if epoch not in available:
            raise FileNotFoundError(f"Missing selected probability file for condition={condition}, seed={seed}, epoch={epoch}")
        with np.load(available[epoch], allow_pickle=False) as data:
            probs = np.asarray(data["probs"], dtype=np.float32)
            targets = np.asarray(data["targets"], dtype=np.int64)
            current_classes = int(data["class_count"]) if "class_count" in data.files else probs.shape[1]
        if targets_ref is None:
            targets_ref = targets
            class_count = current_classes
        elif not np.array_equal(targets_ref, targets):
            raise ValueError(f"Target ordering mismatch for condition={condition}, seed={seed}")
        probs_list.append(probs)
        seeds.append(seed)
        epochs.append(epoch)
    if not probs_list or targets_ref is None:
        raise FileNotFoundError(f"No selected probability runs for condition={condition}")
    return np.stack(probs_list), targets_ref, seeds, epochs, class_count


def aggregate_selected_checkpoint_metrics(
    output_dir: str,
    conditions: Iterable[str],
    evaluation_mode: str = "final_epoch",
    fixed_epoch: int | None = None,
) -> pd.DataFrame:
    """Aggregate one explicitly labelled checkpoint-selection mode."""
    conditions = list(conditions)
    if evaluation_mode not in {"final_epoch", "fixed_common_epoch", "per_seed_best"}:
        raise ValueError(f"Unknown evaluation mode: {evaluation_mode}")
    predictions_root = os.path.join(output_dir, "outputs", "predictions")
    common_epoch = None
    if evaluation_mode in {"final_epoch", "fixed_common_epoch"}:
        common_epoch = _common_epoch(predictions_root, conditions, fixed_epoch if evaluation_mode == "fixed_common_epoch" else None)
    rows: list[dict[str, float | int | str]] = []
    for condition in conditions:
        probs, targets, seeds, epochs, class_count = _load_selected_prob_runs(output_dir, condition, evaluation_mode, common_epoch)
        decomposition = brier_bias_variance_decomposition(probs, targets, class_count)
        rows.append(
            {
                "condition": condition,
                "evaluation_mode": evaluation_mode,
                "common_epoch": common_epoch if common_epoch is not None else "",
                "selected_epochs": "|".join(f"{seed}:{epoch}" for seed, epoch in zip(seeds, epochs, strict=True)),
                "checkpoint_analysis_label": "per-seed-selected checkpoint analysis" if evaluation_mode == "per_seed_best" else "common-epoch checkpoint analysis",
                "num_seeds": len(seeds),
                **decomposition,
                **compute_ensemble_metrics(probs, targets),
                "pairwise_vote_disagreement": compute_pairwise_disagreement(probs, targets),
                "pairwise_kl": compute_pairwise_kl(probs),
                "pairwise_cosine_distance": compute_pairwise_cosine_distance(probs),
            }
        )
    return pd.DataFrame(rows)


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


def save_aggregate_outputs(
    output_dir: str,
    conditions: Iterable[str] | None = None,
    evaluation_mode: str = "final_epoch",
    fixed_epoch: int | None = None,
) -> pd.DataFrame:
    """Aggregate predictions and save the requested CSV files."""
    predictions_root = os.path.join(output_dir, "outputs", "predictions")
    aggregate_dir = os.path.join(output_dir, "aggregate")
    os.makedirs(aggregate_dir, exist_ok=True)
    selected_conditions = list(conditions) if conditions is not None else [name for name in sorted(os.listdir(predictions_root)) if os.path.isdir(os.path.join(predictions_root, name))]
    df = aggregate_condition_epoch_metrics(predictions_root, conditions=selected_conditions)
    main_path = os.path.join(aggregate_dir, "bias_variance_by_epoch.csv")
    for filename in ["bias_variance_by_epoch.csv", "final_bias_variance_summary.csv", "ensemble_metrics_by_epoch.csv", "disagreement_by_epoch.csv"]:
        existing_path = os.path.join(aggregate_dir, filename)
        if os.path.exists(existing_path):
            print(f"WARNING: Overwriting aggregate summary file: {existing_path}")
    df.to_csv(main_path, index=False)

    final_df = aggregate_selected_checkpoint_metrics(
        output_dir,
        selected_conditions,
        evaluation_mode=evaluation_mode,
        fixed_epoch=fixed_epoch,
    ) if not df.empty else df.copy()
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
    return final_df
