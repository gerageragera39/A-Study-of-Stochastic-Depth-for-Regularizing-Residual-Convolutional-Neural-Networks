from __future__ import annotations

import argparse
import json

import pytest
import torch

from cifar_model import train as cifar_train
from cifar_model.model_factory import build_cifar_model
from experiment_utils.checkpoints import CheckpointValidationError, atomic_torch_save, validate_checkpoint_file
from experiment_utils.metrics import append_metrics_row, ensure_metrics_file
from experiment_utils.status import mark_done_if_valid, update_status


def _base_checkpoint(model: torch.nn.Module) -> dict:
    return {
        "format_version": 1,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": 1,
        "condition": "no_sd",
        "dataset": "cifar100",
        "architecture": "resnet20",
        "depth": 20,
        "seed": 1,
        "batch_size": 2,
        "best_val_top1": 50.0,
        "best_val_loss": 1.0,
        "primitive_optimizer_metadata": {"name": "SGD"},
        "precision": "fp32",
        "split_manifest_relative_path": "data/splits/cifar100/split_manifest.csv",
        "split_manifest_hash": "abc",
        "git_commit_hash": "deadbeef",
    }


def test_experiment_utils_checkpoint_round_trip_loads_with_weights_only_and_no_forbidden_prefixes(tmp_path) -> None:
    model = build_cifar_model(condition="no_sd", seed=3, depth=20, pL=0.5, num_classes=100).eval()
    checkpoint = _base_checkpoint(model)
    path = tmp_path / "best_model.pth"

    atomic_torch_save(checkpoint, path, full_validation=True)
    loaded = validate_checkpoint_file(path, full=True)

    restored = build_cifar_model(condition="no_sd", seed=999, depth=20, pL=0.5, num_classes=100).eval()
    restored.load_state_dict(loaded["model_state_dict"])
    x = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(model(x), restored(x))


def test_checkpoint_validation_rejects_corrupted_or_wrapped_state_dict(tmp_path) -> None:
    bad_path = tmp_path / "corrupted.pth"
    bad_path.write_bytes(b"not a torch checkpoint")
    with pytest.raises(Exception):
        validate_checkpoint_file(bad_path)

    model = build_cifar_model(condition="no_sd", seed=3, depth=20, pL=0.5, num_classes=100)
    checkpoint = _base_checkpoint(model)
    checkpoint["model_state_dict"] = {"_orig_mod.conv1.weight": torch.zeros(1)}
    with pytest.raises(CheckpointValidationError, match="prefix"):
        atomic_torch_save(checkpoint, tmp_path / "wrapped.pth")


def test_mark_done_if_valid_requires_finite_metrics_and_valid_best_and_last_checkpoints(tmp_path) -> None:
    model = build_cifar_model(condition="no_sd", seed=3, depth=20, pL=0.5, num_classes=100)
    best = _base_checkpoint(model)
    last = dict(best)
    last.update(
        {
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "global_step": 1,
            "completed_epoch": 1,
            "current_best_metrics": {"epoch": 1, "val_top1": 50.0, "val_loss": 1.0},
        }
    )
    atomic_torch_save(best, tmp_path / "best_model.pth")
    atomic_torch_save(last, tmp_path / "last_model.pth", require_optimizer_state=True)
    ensure_metrics_file(tmp_path / "metrics.csv")
    append_metrics_row(
        tmp_path / "metrics.csv",
        {"record_type": "test", "epoch": 1, "test_loss": 1.0, "test_top1": 25.0, "seed": 1, "condition": "no_sd", "dataset": "cifar100"},
    )
    (tmp_path / "run_config.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    update_status(tmp_path, state="test_complete", current_epoch=1, total_epochs=1, global_step=1, test_complete=True)

    done = mark_done_if_valid(tmp_path)

    assert done.name == "DONE"
    assert done.exists()


def test_cifar_checkpoint_payload_round_trips_rng_training_state_with_weights_only(tmp_path) -> None:
    model = build_cifar_model(condition="no_sd", seed=1, depth=20, pL=0.5, num_classes=100)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1])
    generator = torch.Generator().manual_seed(1)
    args = argparse.Namespace(
        condition="no_sd",
        dataset="cifar100",
        depth=20,
        seed=1,
        batch_size=2,
        lr=0.1,
        momentum=0.9,
        nesterov=True,
        weight_decay=1e-4,
        lr_gamma=0.1,
        lr_milestones_resolved=[1],
        precision="fp32",
    )
    payload = cifar_train.checkpoint_payload(
        args=args,
        model=model,
        epoch=1,
        best={"epoch": 1, "val_top1": 5.0, "val_loss": 3.0},
        optimizer=optimizer,
        scheduler=scheduler,
        generator=generator,
        global_step=2,
    )
    path = tmp_path / "last_model.pth"

    cifar_train.atomic_save_checkpoint(path, payload, require_optimizer=True, verify_full_load=True)
    loaded = cifar_train.validate_checkpoint_file(path, require_optimizer=True)

    assert loaded["completed_epoch"] == 1
    assert loaded["global_step"] == 2
    assert "python_random_state" in loaded
    assert not any(key.startswith(("_orig_mod.", "module.")) for key in loaded["model_state_dict"])
