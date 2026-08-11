"""Atomic CIFAR-100 ResNet-110 training entry point.

One invocation trains exactly one dataset x batch size x condition x seed model.
The four experimental conditions share this loop, DataLoader construction,
optimizer, scheduler, checkpointing, precision and logging implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import signal
from collections import Counter
import socket
import sys
import tempfile
import time
import traceback
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR


from experiment_utils import (
    append_metrics_row as eu_append_metrics_row,
    atomic_torch_save as eu_atomic_torch_save,
    capture_rng_state as eu_capture_rng_state,
    collect_environment_metadata as eu_collect_environment_metadata,
    file_sha256 as eu_file_sha256,
    git_commit_hash as eu_git_commit_hash,
    install_signal_handlers as eu_install_signal_handlers,
    last_cumulative_training_time as eu_last_cumulative_training_time,
    mark_done_if_valid as eu_mark_done_if_valid,
    metrics_are_finite as eu_metrics_are_finite,
    restore_rng_state as eu_restore_rng_state,
    seed_everything as eu_seed_everything,
    validate_checkpoint_file as eu_validate_checkpoint_file,
)

from .data_loader import create_cifar100_datasets, create_synthetic_cifar100_datasets, load_cifar100_official_test, make_cifar100_dataloaders
from .model_factory import CIFAR_CONDITIONS, build_cifar_model, describe_cifar_model, shared_parameter_hash

try:
    import torchvision
except Exception:  # pragma: no cover - torchvision import failures are reported in metadata.
    torchvision = None

METRIC_COLUMNS = [
    "record_type",
    "epoch",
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
    "best_epoch",
    "best_val_top1",
    "best_val_loss",
    "seed",
    "condition",
    "dataset",
    "architecture",
    "depth",
    "batch_size",
    "precision",
]

_INTERRUPTION: dict[str, Any] = {"requested": False, "reason": None}


class ControlledInterruption(InterruptedError):
    """Raised after a safe batch boundary when a termination signal arrives."""



def _request_interruption(signum: int, _frame: Any) -> None:
    _INTERRUPTION["requested"] = True
    _INTERRUPTION["reason"] = signal.Signals(signum).name


def install_signal_handlers() -> Any:
    """Register safe interruption handlers for cluster timeout warnings."""
    return eu_install_signal_handlers()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_name, path)


def sha256_file(path: Path) -> str | None:
    return eu_file_sha256(path) if path.exists() else None


def git_commit() -> str | None:
    return eu_git_commit_hash(Path.cwd())


def environment_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return eu_collect_environment_metadata(
        precision=args.precision,
        compile_enabled=bool(args.compile),
        deterministic=bool(args.deterministic),
        performance_mode=bool(args.performance_mode),
        num_workers=int(args.num_workers or 0),
        repo_root=Path.cwd(),
    )


def configure_reproducibility(seed: int, *, deterministic: bool, performance_mode: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = bool(performance_mode)
    torch.set_float32_matmul_precision("high")


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def optimizer_for(model: nn.Module, lr: float, momentum: float, weight_decay: float, nesterov: bool) -> optim.Optimizer:
    return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)


def parse_milestones(text: str | None, epochs: int) -> list[int]:
    if not text:
        return [int(epochs * 0.5), int(epochs * 0.75)]
    return [int(piece.strip()) for piece in text.split(",") if piece.strip()]


def output_directory(args: argparse.Namespace) -> Path:
    if args.output_dir:
        run_dir = Path(args.output_dir).expanduser().resolve()
    else:
        active_root = args.active_results_root or os.environ.get("ACTIVE_RESULTS_ROOT")
        if active_root:
            root = Path(active_root).expanduser()
        elif os.environ.get("HPCVAULT"):
            root = Path(os.environ["HPCVAULT"]).expanduser() / "results"
        else:
            raise RuntimeError("No persistent results path configured. Pass --output-dir or --active-results-root, or set ACTIVE_RESULTS_ROOT/HPCVAULT.")
        run_dir = root / "cifar" / "cifar100" / f"resnet{args.depth}" / f"batch_{args.batch_size}" / args.condition / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    probe = run_dir / ".write_probe"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    return run_dir


def state_dict_for_checkpoint(model: nn.Module) -> dict[str, torch.Tensor]:
    module = model._orig_mod if hasattr(model, "_orig_mod") else model
    result = {}
    for key, value in module.state_dict().items():
        clean_key = key.removeprefix("module.").removeprefix("_orig_mod.")
        if clean_key.startswith("_orig_mod."):
            raise ValueError(f"Checkpoint key still contains _orig_mod prefix: {key}")
        result[clean_key] = value.detach().cpu()
    return result


def primitive_numpy_state() -> dict[str, Any]:
    name, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
    return {"name": name, "keys": keys.tolist(), "pos": int(pos), "has_gauss": int(has_gauss), "cached_gaussian": float(cached_gaussian)}


def restore_numpy_state(state: dict[str, Any]) -> None:
    np.random.set_state((state["name"], np.asarray(state["keys"], dtype=np.uint32), int(state["pos"]), int(state["has_gauss"]), float(state["cached_gaussian"])))


def rng_state(generator: torch.Generator) -> dict[str, Any]:
    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": primitive_numpy_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "dataloader_generator_state": generator.get_state(),
    }


def restore_rng_state(state: dict[str, Any], generator: torch.Generator) -> None:
    if "python_random_state" in state:
        random.setstate(state["python_random_state"])
    if "numpy_random_state" in state:
        restore_numpy_state(state["numpy_random_state"])
    if "torch_cpu_rng_state" in state:
        torch.set_rng_state(state["torch_cpu_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_states"):
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])
    if "dataloader_generator_state" in state:
        generator.set_state(state["dataloader_generator_state"])


def validate_checkpoint_file(path: Path, *, require_optimizer: bool) -> dict[str, Any]:
    return eu_validate_checkpoint_file(path, require_optimizer_state=require_optimizer, full=True, map_location="cpu")


def atomic_save_checkpoint(path: Path, checkpoint: dict[str, Any], *, require_optimizer: bool, verify_full_load: bool = True) -> None:
    eu_atomic_torch_save(
        checkpoint,
        path,
        require_optimizer_state=require_optimizer,
        full_validation=verify_full_load,
    )


def topk_counts(output: torch.Tensor, target: torch.Tensor, num_classes: int) -> tuple[int, int | None]:
    with torch.no_grad():
        pred1 = output.argmax(dim=1)
        top1 = int(pred1.eq(target).sum().item())
        if num_classes < 5:
            return top1, None
        _, pred = output.topk(5, dim=1)
        top5 = int(pred.eq(target.view(-1, 1)).any(dim=1).sum().item())
        return top1, top5


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32" or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def train_one_epoch(model: nn.Module, loader, criterion, optimizer, scaler, device: torch.device, precision: str, num_classes: int, signal_state: Any | None = None, max_batches: int | None = None) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    top1_sum = 0
    top5_sum = 0
    top5_defined = num_classes >= 5
    total = 0
    batches = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        batch_size = int(targets.size(0))
        loss_sum += float(loss.detach().item()) * batch_size
        top1, top5 = topk_counts(outputs.detach(), targets, num_classes)
        top1_sum += top1
        if top5 is not None:
            top5_sum += top5
        total += batch_size
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
        # Termination flags are honored at the epoch boundary, where model,
        # optimizer, scheduler, metrics and data ordering are consistent.
    return {
        "loss": loss_sum / max(total, 1),
        "top1": 100.0 * top1_sum / max(total, 1),
        "top5": 100.0 * top5_sum / max(total, 1) if top5_defined else math.nan,
        "samples": float(total),
        "batches": float(batches),
    }


def evaluate(model: nn.Module, loader, criterion, device: torch.device, precision: str, num_classes: int, max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    top1_sum = 0
    top5_sum = 0
    top5_defined = num_classes >= 5
    total = 0
    with torch.inference_mode():
        for batch_index, (inputs, targets) in enumerate(loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(device, precision):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            batch_size = int(targets.size(0))
            loss_sum += float(loss.item()) * batch_size
            top1, top5 = topk_counts(outputs, targets, num_classes)
            top1_sum += top1
            if top5 is not None:
                top5_sum += top5
            total += batch_size
            if max_batches is not None and batch_index >= max_batches:
                break
    return {
        "loss": loss_sum / max(total, 1),
        "top1": 100.0 * top1_sum / max(total, 1),
        "top5": 100.0 * top5_sum / max(total, 1) if top5_defined else math.nan,
        "samples": float(total),
    }


def append_metric_row(path: Path, row: dict[str, Any]) -> None:
    eu_append_metrics_row(path, row, METRIC_COLUMNS)


def current_lr(optimizer: optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def better_checkpoint(val: dict[str, float], epoch: int, best: dict[str, Any]) -> bool:
    if best["epoch"] is None:
        return True
    if val["top1"] > best["val_top1"]:
        return True
    if val["top1"] == best["val_top1"] and val["loss"] < best["val_loss"]:
        return True
    return False


def serialize_scheduler_state(scheduler: MultiStepLR | None) -> dict[str, Any] | None:
    if scheduler is None:
        return None
    state = dict(scheduler.state_dict())
    milestones = state.get("milestones")
    if isinstance(milestones, Counter):
        state["milestones"] = {int(key): int(value) for key, value in milestones.items()}
    return state


def restore_scheduler_state(scheduler: MultiStepLR, state: dict[str, Any] | None) -> None:
    if state is None:
        return
    restored = dict(state)
    milestones = restored.get("milestones")
    if isinstance(milestones, dict):
        restored["milestones"] = Counter({int(key): int(value) for key, value in milestones.items()})
    scheduler.load_state_dict(restored)


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    model: nn.Module,
    epoch: int,
    best: dict[str, Any],
    optimizer: optim.Optimizer | None = None,
    scheduler: MultiStepLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
    generator: torch.Generator | None = None,
    global_step: int = 0,
    split_manifest_relative_path: str | None = None,
    split_manifest_hash: str | None = None,
) -> dict[str, Any]:
    payload = {
        "format_version": 1,
        "model_state_dict": state_dict_for_checkpoint(model),
        "epoch": int(epoch),
        "condition": args.condition,
        "dataset": args.dataset,
        "architecture": f"resnet{args.depth}",
        "depth": int(args.depth),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "best_val_top1": float(best["val_top1"]),
        "best_val_loss": float(best["val_loss"]),
        "best_epoch": int(best["epoch"] or epoch),
        "primitive_optimizer_metadata": {
            "name": "SGD",
            "lr": float(args.lr),
            "momentum": float(args.momentum),
            "nesterov": bool(args.nesterov),
            "weight_decay": float(args.weight_decay),
            "lr_gamma": float(args.lr_gamma),
            "lr_milestones": list(args.lr_milestones_resolved),
        },
        "precision": args.precision,
        "split_manifest_relative_path": split_manifest_relative_path,
        "split_manifest_hash": split_manifest_hash,
        "git_commit_hash": git_commit(),
    }
    if optimizer is not None:
        payload.update(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": serialize_scheduler_state(scheduler),
                "amp_scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "current_best_metrics": dict(best),
                "global_step": int(global_step),
                "completed_epoch": int(epoch),
            }
        )
        if generator is not None:
            payload.update(eu_capture_rng_state(generator))
    return payload


def update_status(path: Path, **updates: Any) -> None:
    status = {}
    if path.exists():
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            status = {}
    status.update(updates)
    status["last_update_time"] = utc_now()
    atomic_write_json(path, status)


def write_run_config(path: Path, args: argparse.Namespace, model_hash: str, run_dir: Path) -> None:
    spec = describe_cifar_model(args.condition, args.depth, args.pL).__dict__
    split_config_path = Path(args.split_dir) / "split_config.json"
    split_config = json.loads(split_config_path.read_text(encoding="utf-8")) if split_config_path.exists() else None
    payload = {
        "dataset": args.dataset,
        "condition": args.condition,
        "seed": args.seed,
        "split_seed": 42,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "lr_milestones": args.lr_milestones_resolved,
        "lr_gamma": args.lr_gamma,
        "optimizer": "SGD",
        "momentum": args.momentum,
        "nesterov": args.nesterov,
        "weight_decay": args.weight_decay,
        "loss": "CrossEntropyLoss",
        "pL": args.pL,
        "precision": args.precision,
        "compile": args.compile,
        "performance_mode": args.performance_mode,
        "deterministic": args.deterministic,
        "num_workers": args.num_workers,
        "data_dir": str(args.data_dir),
        "split_dir": str(args.split_dir),
        "dataset_split_config": split_config,
        "model_spec": spec,
        "shared_parameter_hash": model_hash,
        "initialization_note": "All conditions rebuild with the same training seed before construction; stochastic depth and residual dropout add no trainable parameters.",
        "run_dir": str(run_dir),
        "environment": environment_metadata(args),
    }
    atomic_write_json(path, payload)


def load_resume_checkpoint(path: Path) -> dict[str, Any]:
    return validate_checkpoint_file(path, require_optimizer=True)


def load_model_state(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    module = model._orig_mod if hasattr(model, "_orig_mod") else model
    module.load_state_dict(state_dict, strict=True)


def non_finite_metric_rows(path: Path) -> list[tuple[int, str, str]]:
    bad = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for line_no, row in enumerate(csv.DictReader(handle), start=2):
            for key, value in row.items():
                if not value or key in {"record_type", "condition", "dataset", "architecture", "precision"}:
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    bad.append((line_no, key, value))
    return bad


def remove_existing_test_rows(metrics_path: Path) -> None:
    if not metrics_path.exists():
        return
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("record_type") != "test"]
    fd, tmp_name = tempfile.mkstemp(prefix=f".{metrics_path.name}.", suffix=".tmp", dir=metrics_path.parent)
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in METRIC_COLUMNS})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_name, metrics_path)


def run_test_only(args: argparse.Namespace) -> Path:
    args.lr_milestones_resolved = parse_milestones(args.lr_milestones, args.epochs)
    run_dir = output_directory(args)
    metrics_path = run_dir / "metrics.csv"
    status_path = run_dir / "status.json"
    config_path = run_dir / "run_config.json"
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_model.pth"
    if not config_path.exists():
        raise FileNotFoundError(f"test-only requires run_config.json: {config_path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    args.condition = str(run_config.get("condition", args.condition))
    args.seed = int(run_config.get("seed", args.seed))
    args.batch_size = int(run_config.get("batch_size", args.batch_size))
    args.pL = float(run_config.get("pL", args.pL))
    args.precision = str(run_config.get("precision", args.precision))
    args.num_workers = int(run_config.get("num_workers", args.num_workers or 0))
    generator = eu_seed_everything(args.seed, deterministic=args.deterministic, performance_mode=args.performance_mode)
    checkpoint = validate_checkpoint_file(best_path, require_optimizer=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cifar_model(condition=str(checkpoint.get("condition", args.condition)), seed=int(checkpoint.get("seed", args.seed)), depth=int(checkpoint.get("depth", args.depth)), pL=args.pL, num_classes=100)
    model.to(device)
    load_model_state(model, checkpoint["model_state_dict"])
    test_dataset = load_cifar100_official_test(args.data_dir)
    _, _, test_loader = make_cifar100_dataloaders(test_dataset, test_dataset, test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, generator=generator)
    criterion = nn.CrossEntropyLoss()
    test_metrics = evaluate(model, test_loader, criterion, device, args.precision, 100, getattr(args, "max_test_batches", None))
    remove_existing_test_rows(metrics_path)
    best_epoch = int(checkpoint.get("best_epoch", checkpoint.get("epoch", 0)))
    append_metric_row(
        metrics_path,
        {
            "record_type": "test",
            "epoch": checkpoint["epoch"],
            "test_loss": test_metrics["loss"],
            "test_top1": test_metrics["top1"],
            "test_top5": test_metrics["top5"],
            "best_epoch": best_epoch,
            "best_val_top1": checkpoint["best_val_top1"],
            "best_val_loss": checkpoint["best_val_loss"],
            "seed": checkpoint.get("seed", args.seed),
            "condition": checkpoint.get("condition", args.condition),
            "dataset": checkpoint.get("dataset", args.dataset),
            "architecture": checkpoint.get("architecture", f"resnet{args.depth}"),
            "depth": checkpoint.get("depth", args.depth),
            "batch_size": checkpoint.get("batch_size", args.batch_size),
            "precision": checkpoint.get("precision", args.precision),
        },
    )
    if not last_path.exists():
        raise FileNotFoundError(f"Cannot mark DONE without last_model.pth: {last_path}")
    validate_checkpoint_file(last_path, require_optimizer=True)
    if not eu_metrics_are_finite(metrics_path):
        raise ValueError("metrics.csv contains non-finite values")
    update_status(status_path, state="test_complete", test_complete=True, current_epoch=int(checkpoint.get("epoch", 0)), global_step=None, best_epoch=best_epoch, best_validation_metrics={"top1": checkpoint["best_val_top1"], "loss": checkpoint["best_val_loss"]})
    eu_mark_done_if_valid(run_dir, require_last=True)
    return run_dir


def run_training(args: argparse.Namespace, *, synthetic: bool = False) -> Path:
    signal_state = install_signal_handlers()
    args.lr_milestones_resolved = parse_milestones(args.lr_milestones, args.epochs)
    generator = eu_seed_everything(args.seed, deterministic=args.deterministic, performance_mode=args.performance_mode)
    torch.set_float32_matmul_precision("high")
    run_dir = output_directory(args)
    metrics_path = run_dir / "metrics.csv"
    status_path = run_dir / "status.json"
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_model.pth"
    done_path = run_dir / "DONE"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cifar_model(condition=args.condition, seed=args.seed, depth=args.depth, pL=args.pL, num_classes=100)
    init_hash = shared_parameter_hash(model)
    model.to(device)
    if args.compile:
        model = torch.compile(model)
    optimizer = optimizer_for(model, args.lr, args.momentum, args.weight_decay, args.nesterov)
    scheduler = MultiStepLR(optimizer, milestones=args.lr_milestones_resolved, gamma=args.lr_gamma)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16" and device.type == "cuda")) if args.precision == "fp16" else None
    write_run_config(run_dir / "run_config.json", args, init_hash, run_dir)
    update_status(
        status_path,
        state="running",
        current_epoch=0,
        total_epochs=args.epochs,
        global_step=0,
        interruption_reason=None,
        error_type=None,
        error_message=None,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        host=socket.gethostname(),
        best_epoch=None,
        best_validation_metrics=None,
        test_complete=False,
    )
    if synthetic:
        train_dataset, val_dataset, test_dataset = create_synthetic_cifar100_datasets(args.smoke_train_size, args.smoke_val_size, args.smoke_test_size)
        split_manifest_relative_path = None
        split_manifest_hash = None
    else:
        train_dataset, val_dataset, test_dataset = create_cifar100_datasets(args.data_dir, args.split_dir)
        manifest = Path(args.split_dir) / "split_manifest.csv"
        split_manifest_relative_path = os.path.relpath(manifest, Path.cwd()) if manifest.exists() else None
        split_manifest_hash = sha256_file(manifest)
    train_loader, val_loader, test_loader = make_cifar100_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        generator=generator,
    )
    start_epoch = 1
    global_step = 0
    best = {"epoch": None, "val_top1": -math.inf, "val_loss": math.inf}
    if args.resume:
        resume_path = last_path if args.resume is True else Path(args.resume)
        checkpoint = load_resume_checkpoint(resume_path)
        load_model_state(model, checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") is not None:
            restore_scheduler_state(scheduler, checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint.get("amp_scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["amp_scaler_state_dict"])
        best = dict(checkpoint.get("current_best_metrics") or {"epoch": checkpoint.get("best_epoch"), "val_top1": checkpoint.get("best_val_top1"), "val_loss": checkpoint.get("best_val_loss")})
        global_step = int(checkpoint.get("global_step", 0))
        start_epoch = int(checkpoint.get("completed_epoch", checkpoint.get("epoch", 0))) + 1
        eu_restore_rng_state(checkpoint, generator)
    cumulative_time = eu_last_cumulative_training_time(metrics_path) if args.resume else 0.0
    resumed_cumulative_time = cumulative_time
    benchmark_validation_times: list[float] = []
    benchmark_checkpoint_times: list[float] = []
    last_completed_epoch = start_epoch - 1
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if signal_state.should_stop:
                raise InterruptedError(str(signal_state.reason))
            epoch_start = time.perf_counter()
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, args.precision, 100, signal_state, getattr(args, "max_train_batches", None))
            global_step += int(train_metrics["batches"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            validation_start = time.perf_counter()
            val_metrics = evaluate(model, val_loader, criterion, device, args.precision, 100, getattr(args, "max_val_batches", None))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            benchmark_validation_times.append(time.perf_counter() - validation_start)
            epoch_time = time.perf_counter() - epoch_start
            cumulative_time += epoch_time
            if better_checkpoint(val_metrics, epoch, best):
                best = {"epoch": epoch, "val_top1": float(val_metrics["top1"]), "val_loss": float(val_metrics["loss"])}
                checkpoint_start = time.perf_counter()
                atomic_save_checkpoint(
                    best_path,
                    checkpoint_payload(
                        args=args,
                        model=model,
                        epoch=epoch,
                        best=best,
                        split_manifest_relative_path=split_manifest_relative_path,
                        split_manifest_hash=split_manifest_hash,
                    ),
                    require_optimizer=False,
                    verify_full_load=True,
                )
                benchmark_checkpoint_times.append(time.perf_counter() - checkpoint_start)
            samples_per_second = train_metrics["samples"] / epoch_time if epoch_time > 0 else math.nan
            append_metric_row(
                metrics_path,
                {
                    "record_type": "epoch",
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_top1": train_metrics["top1"],
                    "train_top5": train_metrics["top5"],
                    "val_loss": val_metrics["loss"],
                    "val_top1": val_metrics["top1"],
                    "val_top5": val_metrics["top5"],
                    "learning_rate": current_lr(optimizer),
                    "epoch_time_seconds": epoch_time,
                    "cumulative_training_time_seconds": cumulative_time,
                    "samples_per_second": samples_per_second,
                    "best_epoch": best["epoch"],
                    "best_val_top1": best["val_top1"],
                    "best_val_loss": best["val_loss"],
                    "seed": args.seed,
                    "condition": args.condition,
                    "dataset": args.dataset,
                    "architecture": f"resnet{args.depth}",
                    "depth": args.depth,
                    "batch_size": args.batch_size,
                    "precision": args.precision,
                },
            )
            scheduler.step()
            verify_last = args.full_load_verify_every > 0 and (epoch % args.full_load_verify_every == 0 or epoch == args.epochs)
            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                checkpoint_start = time.perf_counter()
                atomic_save_checkpoint(
                    last_path,
                    checkpoint_payload(
                        args=args,
                        model=model,
                        epoch=epoch,
                        best=best,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        generator=generator,
                        global_step=global_step,
                        split_manifest_relative_path=split_manifest_relative_path,
                        split_manifest_hash=split_manifest_hash,
                    ),
                    require_optimizer=True,
                    verify_full_load=verify_last,
                )
                benchmark_checkpoint_times.append(time.perf_counter() - checkpoint_start)
            update_status(
                status_path,
                state="running",
                current_epoch=epoch,
                total_epochs=args.epochs,
                global_step=global_step,
                best_epoch=best["epoch"],
                best_validation_metrics={"top1": best["val_top1"], "loss": best["val_loss"]},
            )
            last_completed_epoch = epoch
            if signal_state.should_stop:
                raise ControlledInterruption(str(signal_state.reason))
            if args.benchmark_epochs and epoch >= args.benchmark_epochs:
                benchmark_elapsed = cumulative_time - resumed_cumulative_time
                projected = benchmark_elapsed / (epoch - start_epoch + 1) * 300.0
                peak_memory = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                print(f"Benchmark epochs: {epoch - start_epoch + 1}")
                print(f"Seconds per epoch: {benchmark_elapsed / (epoch - start_epoch + 1):.3f}")
                print(f"Projected 300-epoch runtime seconds: {projected:.3f}")
                print(f"Peak CUDA memory bytes: {peak_memory}")
                print(f"Samples per second: {samples_per_second:.3f}")
                checkpoint_start = time.perf_counter()
                atomic_save_checkpoint(
                    last_path,
                    checkpoint_payload(args=args, model=model, epoch=epoch, best=best, optimizer=optimizer, scheduler=scheduler, scaler=scaler, generator=generator, global_step=global_step, split_manifest_relative_path=split_manifest_relative_path, split_manifest_hash=split_manifest_hash),
                    require_optimizer=True,
                    verify_full_load=True,
                )
                benchmark_checkpoint_times.append(time.perf_counter() - checkpoint_start)
                print(f"Checkpoint size bytes: {last_path.stat().st_size}")
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                test_start = time.perf_counter()
                benchmark_test = evaluate(model, test_loader, criterion, device, args.precision, 100, getattr(args, "max_test_batches", None))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                test_seconds = time.perf_counter() - test_start
                finite_metrics = all(math.isfinite(float(value)) for value in (train_metrics["loss"], val_metrics["loss"], benchmark_test["loss"]))
                benchmark_report = {
                    "benchmark_only": True,
                    "epochs_completed": epoch - start_epoch + 1,
                    "seconds_per_epoch": benchmark_elapsed / (epoch - start_epoch + 1),
                    "projected_300_epoch_runtime_seconds": projected,
                    "peak_cuda_memory_bytes": peak_memory,
                    "samples_per_second": samples_per_second,
                    "validation_time_seconds_total": sum(benchmark_validation_times),
                    "validation_time_seconds_mean": sum(benchmark_validation_times) / len(benchmark_validation_times),
                    "checkpoint_save_time_seconds_total": sum(benchmark_checkpoint_times),
                    "checkpoint_size_bytes": last_path.stat().st_size,
                    "test_time_seconds": test_seconds,
                    "technical_test_metrics": benchmark_test,
                    "finite_metrics": finite_metrics,
                    "output_directory": str(run_dir),
                    "output_directory_persistent_check": run_dir.exists() and os.access(run_dir, os.W_OK),
                    "precision": args.precision,
                }
                atomic_write_json(run_dir / "benchmark_report.json", benchmark_report)
                print(f"Validation time seconds total: {benchmark_report['validation_time_seconds_total']:.3f}")
                print(f"Checkpoint save time seconds total: {benchmark_report['checkpoint_save_time_seconds_total']:.3f}")
                print(f"Technical test time seconds: {test_seconds:.3f}")
                print(f"Finite metrics: {finite_metrics}")
                update_status(status_path, state="interrupted", interruption_reason="benchmark_completed", current_epoch=epoch, total_epochs=args.epochs, global_step=global_step, best_epoch=best["epoch"], best_validation_metrics={"top1": best["val_top1"], "loss": best["val_loss"]}, test_complete=False)
                return run_dir
        update_status(status_path, state="training_complete", current_epoch=args.epochs, global_step=global_step)
        validate_checkpoint_file(best_path, require_optimizer=False)
        best_checkpoint = validate_checkpoint_file(best_path, require_optimizer=False)
        load_model_state(model, best_checkpoint["model_state_dict"])
        test_metrics = evaluate(model, test_loader, criterion, device, args.precision, 100, getattr(args, "max_test_batches", None))
        append_metric_row(
            metrics_path,
            {
                "record_type": "test",
                "epoch": best_checkpoint["epoch"],
                "test_loss": test_metrics["loss"],
                "test_top1": test_metrics["top1"],
                "test_top5": test_metrics["top5"],
                "best_epoch": best["epoch"],
                "best_val_top1": best["val_top1"],
                "best_val_loss": best["val_loss"],
                "seed": args.seed,
                "condition": args.condition,
                "dataset": args.dataset,
                "architecture": f"resnet{args.depth}",
                "depth": args.depth,
                "batch_size": args.batch_size,
                "precision": args.precision,
            },
        )
        validate_checkpoint_file(last_path, require_optimizer=True)
        bad_metrics = non_finite_metric_rows(metrics_path)
        if bad_metrics:
            raise ValueError(f"metrics.csv contains non-finite numeric values: {bad_metrics[:5]}")
        required = [metrics_path, run_dir / "run_config.json", status_path, best_path, last_path]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"Required active result files are missing: {missing}")
        update_status(status_path, state="test_complete", test_complete=True, current_epoch=args.epochs, global_step=global_step)
        eu_mark_done_if_valid(run_dir, require_last=True)
        if args.archive_results_root:
            archive_target = (
                Path(args.archive_results_root)
                / "cifar"
                / args.dataset
                / f"resnet{args.depth}"
                / f"batch_{args.batch_size}"
                / args.condition
                / f"seed_{args.seed}"
            )
            archive_target.parent.mkdir(parents=True, exist_ok=True)
            if archive_target.exists():
                shutil.rmtree(archive_target)
            shutil.copytree(run_dir, archive_target)
            update_status(status_path, state="archived")
        return run_dir
    except (ControlledInterruption, InterruptedError, KeyboardInterrupt) as exc:
        atomic_save_checkpoint(
            last_path,
            checkpoint_payload(args=args, model=model, epoch=last_completed_epoch, best=best, optimizer=optimizer, scheduler=scheduler, scaler=scaler, generator=generator, global_step=global_step, split_manifest_relative_path=split_manifest_relative_path, split_manifest_hash=split_manifest_hash),
            require_optimizer=True,
            verify_full_load=False,
        )
        update_status(status_path, state="interrupted", interruption_reason=str(exc), current_epoch=last_completed_epoch, global_step=global_step)
        raise SystemExit(130)
    except Exception as exc:
        try:
            atomic_save_checkpoint(
                last_path,
                checkpoint_payload(args=args, model=model, epoch=last_completed_epoch, best=best, optimizer=optimizer, scheduler=scheduler, scaler=scaler, generator=generator, global_step=global_step, split_manifest_relative_path=split_manifest_relative_path, split_manifest_hash=split_manifest_hash),
                require_optimizer=True,
                verify_full_load=False,
            )
        except Exception:
            pass
        update_status(status_path, state="failed", error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc(), current_epoch=last_completed_epoch, global_step=global_step)
        raise


def run_smoke_test(args: argparse.Namespace) -> None:
    """Exercise all CIFAR conditions and one tiny train/val/test cycle."""
    tmp_root = Path(tempfile.mkdtemp(prefix="cifar_smoke_"))
    try:
        for condition in CIFAR_CONDITIONS:
            model = build_cifar_model(condition=condition, seed=args.seed, depth=args.depth, pL=args.pL)
            model.eval()
            with torch.inference_mode():
                output = model(torch.randn(2, 3, 32, 32))
            if tuple(output.shape) != (2, 100):
                raise AssertionError(f"Forward shape failed for {condition}: {tuple(output.shape)}")
        smoke_args = argparse.Namespace(**vars(args))
        smoke_args.output_dir = str(tmp_root)
        smoke_args.active_results_root = None
        smoke_args.archive_results_root = None
        smoke_args.condition = args.condition
        smoke_args.epochs = min(args.epochs, 1)
        smoke_args.batch_size = min(args.batch_size, 8)
        smoke_args.depth = args.depth
        smoke_args.compile = False
        smoke_args.resume = False
        smoke_args.benchmark_epochs = None
        smoke_args.checkpoint_every = 1
        smoke_args.full_load_verify_every = 1
        run_dir = run_training(smoke_args, synthetic=True)
        print(f"Smoke test passed: {run_dir}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one CIFAR-100 ResNet condition for one seed.")
    parser.add_argument("--dataset", default="cifar100", choices=["cifar100"])
    parser.add_argument("--condition", default="no_sd", choices=list(CIFAR_CONDITIONS))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr-milestones", default=None, help="Comma-separated epochs. Default is 50 percent and 75 percent of --epochs.")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, required=False, default=129143)
    parser.add_argument("--pL", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--active-results-root", default=None)
    parser.add_argument("--archive-results-root", default=None)
    parser.add_argument("--resume", nargs="?", const=True, default=False)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--performance-mode", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--data-dir", "--data-root", dest="data_dir", default="data/processed/cifar100")
    parser.add_argument("--split-dir", default="data/splits/cifar100")
    parser.add_argument("--depth", type=int, default=110)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--nesterov", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--benchmark-epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Limit batches per train epoch for technical smoke tests only.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Limit validation batches for technical smoke tests only.")
    parser.add_argument("--max-test-batches", type=int, default=None, help="Limit test batches for technical smoke tests only.")
    parser.add_argument("--full-load-verify-every", type=int, default=10)
    parser.add_argument("--test-only", action="store_true", help="Recover missing final test evaluation from best_model.pth without training.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-train-size", type=int, default=16)
    parser.add_argument("--smoke-val-size", type=int, default=8)
    parser.add_argument("--smoke-test-size", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.performance_mode and args.deterministic:
        raise SystemExit("--performance-mode and --deterministic are mutually exclusive.")
    if args.checkpoint_every < 1:
        raise SystemExit("--checkpoint-every must be >= 1.")
    if not 0.0 < args.pL <= 1.0:
        raise SystemExit("--pL must be in (0, 1].")
    if args.test_only:
        run_dir = run_test_only(args)
        print(f"Test-only recovery completed: {run_dir}")
    elif args.smoke_test:
        args.depth = min(args.depth, 20)
        args.epochs = min(args.epochs, 1)
        args.num_workers = 0 if args.num_workers is None else args.num_workers
        run_smoke_test(args)
    else:
        run_dir = run_training(args, synthetic=False)
        print(f"Run completed: {run_dir}")


if __name__ == "__main__":
    main()
