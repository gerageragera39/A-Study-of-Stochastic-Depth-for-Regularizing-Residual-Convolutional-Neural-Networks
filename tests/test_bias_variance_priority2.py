from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cifar_bias_variance_experiment import run_bias_variance_experiment as bv
from cifar_bias_variance_experiment.analysis import aggregate_selected_checkpoint_metrics, save_aggregate_outputs
from cifar_bias_variance_experiment.data_loader import _validate_cifar_indices


def test_bias_variance_cli_accepts_space_and_comma_lists() -> None:
    seeds = bv.parse_seed_list(["129143", "363801,548357"], None)
    assert seeds == [129143, 363801, 548357]
    specs = bv.parse_conditions(["no_sd", "sd_per_sample,dropout"])
    assert [spec.directory_name for spec in specs] == ["no_sd", "sd_per_sample", "dropout"]


def test_bias_variance_final_marker_requires_five_seeds(tmp_path: Path) -> None:
    args = bv.build_parser().parse_args(["--out", str(tmp_path), "--seeds", "1", "2", "3"])
    specs = bv.parse_conditions(args.conditions)
    bv.save_metadata(args, [1, 2, 3], specs, final_ready=False)
    config = json.loads((tmp_path / "config.json").read_text())
    seeds = json.loads((tmp_path / "seeds.json").read_text())
    assert config["official_test_used_for_validation"] is False
    assert config["final_experiment_ready"] is False
    assert seeds["minimum_final_bias_variance_seeds"] == 5
    assert "not a final" in seeds["warning"]


def test_bias_variance_cifar_split_validation_contract() -> None:
    train = np.arange(45_000, dtype=np.int64)
    val = np.arange(45_000, 50_000, dtype=np.int64)
    _validate_cifar_indices(train, val)
    with pytest.raises(ValueError, match="overlap"):
        _validate_cifar_indices(train, np.arange(44_999, 49_999, dtype=np.int64))


def test_bias_variance_default_prob_artifacts_aggregate(tmp_path: Path) -> None:
    predictions = tmp_path / "outputs" / "predictions" / "no_sd"
    targets = np.array([0, 1, 2, 3], dtype=np.int64)
    for seed in [1, 2]:
        seed_dir = predictions / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        probs = np.full((4, 100), 1e-4, dtype=np.float32)
        probs[np.arange(4), targets] = 0.9901
        np.savez_compressed(
            seed_dir / "epoch_300_probs.npz",
            probs=probs,
            targets=targets,
            epoch=np.asarray(300, dtype=np.int64),
            seed=np.asarray(seed, dtype=np.int64),
            condition=np.asarray("no_sd"),
            class_count=np.asarray(100, dtype=np.int64),
        )
    df = save_aggregate_outputs(str(tmp_path), conditions=["no_sd"])
    assert list(df["condition"]) == ["no_sd"]
    assert int(df.loc[0, "num_seeds"]) == 2
    assert (tmp_path / "aggregate" / "final_bias_variance_summary.csv").exists()


def test_bias_variance_modes_are_explicit_and_never_mix_epochs_silently(tmp_path: Path) -> None:
    predictions = tmp_path / "outputs" / "predictions" / "no_sd"
    histories = tmp_path / "outputs" / "histories" / "no_sd"
    targets = np.asarray([0, 1], dtype=np.int64)
    for seed, best_epoch in [(1, 2), (2, 1)]:
        seed_dir = predictions / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        for epoch in (1, 2):
            probs = np.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=np.float32)
            np.savez_compressed(seed_dir / f"epoch_{epoch:03d}_probs.npz", probs=probs, targets=targets, seed=seed, epoch=epoch, class_count=2)
        history_dir = histories / f"seed_{seed}"
        history_dir.mkdir(parents=True)
        accuracies = [0.9, 0.8] if best_epoch == 1 else [0.8, 0.9]
        pd.DataFrame({"epoch": [1, 2], "val_accuracy": accuracies}).to_csv(history_dir / "history.csv", index=False)

    final = aggregate_selected_checkpoint_metrics(str(tmp_path), ["no_sd"], evaluation_mode="final_epoch")
    fixed = aggregate_selected_checkpoint_metrics(str(tmp_path), ["no_sd"], evaluation_mode="fixed_common_epoch", fixed_epoch=1)
    per_seed = aggregate_selected_checkpoint_metrics(str(tmp_path), ["no_sd"], evaluation_mode="per_seed_best")

    assert final.loc[0, "common_epoch"] == 2
    assert fixed.loc[0, "common_epoch"] == 1
    assert per_seed.loc[0, "selected_epochs"] == "1:2|2:1"
    assert per_seed.loc[0, "checkpoint_analysis_label"] == "per-seed-selected checkpoint analysis"


def test_main_reuse_rejects_incompatible_config(tmp_path: Path) -> None:
    args = bv.build_parser().parse_args([
        "--out", str(tmp_path / "bv"),
        "--reuse-main-results-root", str(tmp_path / "results"),
        "--seeds", "7",
        "--conditions", "no_sd",
        "--epochs", "300",
        "--batch", "256",
    ])
    run_dir = tmp_path / "results" / "cifar" / "cifar100" / "resnet110" / "batch_256" / "no_sd" / "seed_7"
    run_dir.mkdir(parents=True)
    (run_dir / "DONE").write_text("done\n")
    (run_dir / "run_config.json").write_text(json.dumps({"dataset": "cifar100", "condition": "no_sd", "seed": 7, "batch_size": 128, "epochs": 300, "pL": 0.5, "model_spec": {"depth": 110}}))
    # Checkpoints are intentionally absent; incomplete runs are skipped without a rejection file.
    assert bv.try_reuse_main_run(args, bv.ALL_CONDITIONS["no_sd"], 7) is False
