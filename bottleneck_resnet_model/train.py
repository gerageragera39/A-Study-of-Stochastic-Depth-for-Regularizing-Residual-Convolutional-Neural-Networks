"""Atomic bottleneck ResNet training entry point.

One process trains exactly one dataset x batch size x condition x seed run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import signal
import socket
import sys
import tempfile
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader, Dataset
import torchvision

from experiment_utils import (
    append_metrics_row as shared_append_metrics_row,
    atomic_torch_save as shared_atomic_torch_save,
    capture_rng_state,
    collect_environment_metadata,
    create_precision_context,
    file_sha256 as shared_file_sha256,
    git_commit_hash,
    hash_shared_parameters,
    install_signal_handlers as shared_install_signal_handlers,
    last_cumulative_training_time,
    load_weights_only as shared_load_weights_only,
    mark_done_if_valid,
    metrics_are_finite,
    restore_rng_state as shared_restore_rng_state,
    seed_everything,
    update_status as shared_update_status,
    validate_checkpoint_file as shared_validate_checkpoint_file,
)

from .data_loader import (
    SUPPORTED_BOTTLENECK_DATASETS,
    load_normalization_statistics,
    make_bottleneck_dataloaders,
    load_processed_bottleneck_datasets,
)
from .model_factory import BOTTLENECK_CONDITIONS, build_bottleneck_model
from .utils import MOMENTUM, WEIGHT_DECAY

ARCHITECTURE = "resnet101"
DEPTH = 101
CHECKPOINT_FORMAT_VERSION = 1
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

_TERMINATION_REQUEST: dict[str, str | None] = {"reason": None}


class SmokeDataset(Dataset):
    """Tiny deterministic synthetic image dataset for smoke tests."""

    def __init__(self, *, size: int, num_classes: int, image_size: int = 64) -> None:
        self.size = size
        self.num_classes = num_classes
        generator = torch.Generator().manual_seed(1234 + size + num_classes)
        self.images = torch.randn(size, 3, image_size, image_size, generator=generator)
        self.targets = torch.arange(size) % num_classes

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.targets[index]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _install_signal_handlers():
    return shared_install_signal_handlers()


def set_training_seed(seed: int, *, deterministic: bool, performance_mode: bool) -> torch.Generator:
    """Seed all training RNGs and return a dedicated DataLoader generator."""
    return seed_everything(seed, deterministic=deterministic, performance_mode=performance_mode)


def numpy_rng_state_to_primitives(state: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "bit_generator": state[0],
        "state": state[1].tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def numpy_rng_state_from_primitives(state: dict[str, Any]) -> tuple[Any, ...]:
    return (
        state["bit_generator"],
        np.asarray(state["state"], dtype=np.uint32),
        int(state["pos"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )


def get_git_commit() -> str:
    return git_commit_hash(Path(__file__).resolve().parents[1]) or "unknown"


def file_sha256(path: Path) -> str:
    return shared_file_sha256(path)


def find_split_manifest(project_root: Path, dataset: str) -> tuple[str, str]:
    manifest = project_root / "data" / "splits" / dataset / "split_manifest.csv"
    if manifest.exists():
        return str(manifest.relative_to(project_root)), file_sha256(manifest)
    return "", ""


def resolve_normalization_file(
    project_root: Path,
    dataset: str,
    override: str | None = None,
) -> Path:
    """Resolve the dataset-specific training normalization metadata."""
    path = Path(override).expanduser() if override else project_root / "data" / "splits" / dataset / "normalization.json"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Normalization statistics for dataset {dataset!r} are missing: {path}. "
            "Generate them with scripts/compute_normalization_statistics.py."
        )
    return path


def clean_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove wrapper prefixes before checkpointing."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        new_key = key
        for prefix in ("module.", "_orig_mod."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        if new_key.startswith("_orig_mod.") or new_key.startswith("module."):
            raise RuntimeError(f"Refusing to checkpoint wrapped state_dict key: {key}")
        cleaned[new_key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value
    return cleaned


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def state_dict_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if torch.is_tensor(tensor):
            digest.update(key.encode("utf-8"))
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def json_atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def torch_load_weights_only(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return shared_load_weights_only(path, map_location=map_location)


def validate_checkpoint_structure(path: Path, *, require_training_state: bool) -> None:
    shared_validate_checkpoint_file(path, require_optimizer_state=require_training_state, full=True, map_location="cpu")


def atomic_torch_save(path: Path, payload: dict[str, Any], *, require_training_state: bool, full_verify: bool) -> None:
    shared_atomic_torch_save(
        payload,
        path,
        require_optimizer_state=require_training_state,
        full_validation=full_verify,
    )


def make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)


def topk_metrics(output: torch.Tensor, target: torch.Tensor, num_classes: int) -> tuple[float, float | None]:
    with torch.no_grad():
        pred1 = output.argmax(dim=1)
        top1 = 100.0 * pred1.eq(target).sum().item() / max(1, target.numel())
        if num_classes < 5:
            return top1, None
        _, pred5 = output.topk(5, dim=1)
        top5 = 100.0 * pred5.eq(target.view(-1, 1)).any(dim=1).sum().item() / max(1, target.numel())
        return top1, top5


def autocast_context(device: torch.device, precision: str):
    return create_precision_context(precision, device=device).autocast(device.type)


def move_batch(batch: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    data, target = batch
    return data.to(device, non_blocking=True), target.to(device, non_blocking=True)


def run_train_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    precision: str,
    num_classes: int,
    signal_state: Any | None = None,
    max_batches: int | None = None,
) -> tuple[float, float, float | None, int]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    weighted_top1 = 0.0
    weighted_top5 = 0.0
    top5_defined = num_classes >= 5
    steps = 0
    for batch in loader:
        data, target = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            output = model(data)
            loss = criterion(output, target)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        batch_size = target.size(0)
        top1, top5 = topk_metrics(output.detach(), target, num_classes)
        total_loss += float(loss.detach().item()) * batch_size
        weighted_top1 += top1 * batch_size
        if top5 is not None:
            weighted_top5 += top5 * batch_size
        total_samples += batch_size
        steps += 1
        if max_batches is not None and steps >= max_batches:
            break
        # Termination flags are honored at the epoch boundary, which is the
        # first point where metrics, scheduler state and data ordering form a
        # consistent resumable checkpoint.
    return (
        total_loss / max(1, total_samples),
        weighted_top1 / max(1, total_samples),
        weighted_top5 / max(1, total_samples) if top5_defined else None,
        steps,
    )


def evaluate(
    *,
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    precision: str,
    num_classes: int,
    max_batches: int | None = None,
) -> tuple[float, float, float | None]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    weighted_top1 = 0.0
    weighted_top5 = 0.0
    top5_defined = num_classes >= 5
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            data, target = move_batch(batch, device)
            with autocast_context(device, precision):
                output = model(data)
                loss = criterion(output, target)
            batch_size = target.size(0)
            top1, top5 = topk_metrics(output, target, num_classes)
            total_loss += float(loss.item()) * batch_size
            weighted_top1 += top1 * batch_size
            if top5 is not None:
                weighted_top5 += top5 * batch_size
            total_samples += batch_size
            if max_batches is not None and batch_index >= max_batches:
                break
    return (
        total_loss / max(1, total_samples),
        weighted_top1 / max(1, total_samples),
        weighted_top5 / max(1, total_samples) if top5_defined else None,
    )


def open_metrics_writer(path: Path) -> tuple[Any, csv.DictWriter]:
    exists = path.exists()
    f = path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS)
    if not exists or path.stat().st_size == 0:
        writer.writeheader()
        f.flush()
        os.fsync(f.fileno())
    return f, writer


def write_metric_row(f: Any, writer: csv.DictWriter, row: dict[str, Any]) -> None:
    cleaned = {key: row.get(key, "") for key in METRIC_COLUMNS}
    for key, value in cleaned.items():
        if value is None:
            cleaned[key] = ""
    writer.writerow(cleaned)
    f.flush()
    os.fsync(f.fileno())


def ensure_no_nan_metrics(path: Path) -> None:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=2):
            for key, value in row.items():
                if value == "" or key in {"record_type", "condition", "dataset", "architecture", "precision"}:
                    continue
                try:
                    numeric = float(value)
                except ValueError:
                    continue
                if math.isnan(numeric) or math.isinf(numeric):
                    raise RuntimeError(f"metrics.csv contains non-finite value at row {row_num}, column {key}: {value}")


def metrics_has_test_row(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8", newline="") as f:
        return any(row.get("record_type") == "test" for row in csv.DictReader(f))


def status_payload(args: argparse.Namespace, run_dir: Path, state: str, **updates: Any) -> dict[str, Any]:
    payload = {
        "state": state,
        "current_epoch": updates.pop("current_epoch", 0),
        "total_epochs": args.epochs,
        "global_step": updates.pop("global_step", 0),
        "last_update_time": _utc_now(),
        "interruption_reason": updates.pop("interruption_reason", None),
        "error_type": updates.pop("error_type", None),
        "error_message": updates.pop("error_message", None),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "host": socket.gethostname(),
        "best_epoch": updates.pop("best_epoch", 0),
        "best_val_top1": updates.pop("best_val_top1", None),
        "best_val_loss": updates.pop("best_val_loss", None),
        "test_complete": updates.pop("test_complete", False),
        "run_dir": str(run_dir),
    }
    payload.update(updates)
    return payload


def environment_metadata(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    return collect_environment_metadata(
        precision=args.precision,
        compile_enabled=args.compile,
        deterministic=args.deterministic,
        performance_mode=args.performance_mode,
        num_workers=args.num_workers or 0,
        repo_root=Path(__file__).resolve().parents[1],
    ) | {"device": str(device)}


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    active_root = args.active_results_root or os.environ.get("ACTIVE_RESULTS_ROOT")
    if active_root:
        results_root = Path(active_root).expanduser().resolve()
    elif os.environ.get("HPCVAULT"):
        results_root = (Path(os.environ["HPCVAULT"]).expanduser() / "results").resolve()
    else:
        raise RuntimeError("No persistent results root configured. Use --output-dir, --active-results-root, ACTIVE_RESULTS_ROOT, or HPCVAULT.")
    return (
        results_root
        / "bottleneck"
        / args.dataset
        / ARCHITECTURE
        / f"batch_{args.batch_size}"
        / args.condition
        / f"seed_{args.seed}"
    )


def ensure_persistent_writable(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    probe = run_dir / ".write_probe"
    try:
        with probe.open("w", encoding="utf-8") as f:
            f.write("ok")
            f.flush()
            os.fsync(f.fileno())
    finally:
        if probe.exists():
            probe.unlink()



def scheduler_state_to_primitives(scheduler: MultiStepLR | None) -> dict[str, Any]:
    if scheduler is None:
        return {}
    state = dict(scheduler.state_dict())
    milestones = state.get("milestones")
    if milestones is not None:
        state["milestones"] = {str(key): int(value) for key, value in dict(milestones).items()}
    return state


def scheduler_state_from_primitives(state: dict[str, Any]) -> dict[str, Any]:
    from collections import Counter

    restored = dict(state)
    milestones = restored.get("milestones")
    if isinstance(milestones, dict):
        restored["milestones"] = Counter({int(key): int(value) for key, value in milestones.items()})
    return restored

def make_checkpoint_payload(
    *,
    args: argparse.Namespace,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: MultiStepLR | None,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    completed_epoch: int,
    global_step: int,
    best: dict[str, Any],
    split_manifest_relative_path: str,
    split_manifest_hash: str,
    dataloader_generator: torch.Generator,
    training_state: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": clean_state_dict(unwrap_model(model).state_dict()),
        "epoch": int(epoch),
        "condition": args.condition,
        "dataset": args.dataset,
        "architecture": ARCHITECTURE,
        "depth": DEPTH,
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "best_val_top1": float(best.get("val_top1", float("-inf"))),
        "best_val_loss": float(best.get("val_loss", float("inf"))),
        "primitive_optimizer_metadata": {
            "name": "SGD",
            "lr": args.lr,
            "momentum": MOMENTUM,
            "nesterov": True,
            "weight_decay": WEIGHT_DECAY,
            "lr_milestones": args.lr_milestones,
            "lr_gamma": args.lr_gamma,
        },
        "precision": args.precision,
        "split_manifest_relative_path": split_manifest_relative_path,
        "split_manifest_hash": split_manifest_hash,
        "git_commit_hash": get_git_commit(),
    }
    if training_state:
        payload.update(
            {
                "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else {},
                "scheduler_state_dict": scheduler_state_to_primitives(scheduler),
                "amp_scaler_state_dict": scaler.state_dict() if scaler is not None else {},
                "current_best_metrics": best,
                "global_step": int(global_step),
                "completed_epoch": int(completed_epoch),
                **capture_rng_state(dataloader_generator),
                "sampler_state": {},
            }
        )
    return payload


def restore_rng_states(checkpoint: dict[str, Any], dataloader_generator: torch.Generator) -> None:
    rng_state = {
        "python_random_state": checkpoint.get("python_random_state"),
        "numpy_random_state": checkpoint.get("numpy_random_state"),
        "torch_cpu_rng_state": checkpoint.get("torch_cpu_rng_state"),
        "torch_cuda_rng_states": checkpoint.get("torch_cuda_rng_states", checkpoint.get("cuda_rng_states")),
        "dataloader_generator_state": checkpoint.get("dataloader_generator_state"),
    }
    shared_restore_rng_state(rng_state, dataloader_generator)


def is_better(val_top1: float, val_loss: float, epoch: int, best: dict[str, Any]) -> bool:
    best_top1 = float(best.get("val_top1", float("-inf")))
    best_loss = float(best.get("val_loss", float("inf")))
    best_epoch = int(best.get("epoch", 10**9))
    if val_top1 > best_top1:
        return True
    if val_top1 == best_top1 and val_loss < best_loss:
        return True
    if val_top1 == best_top1 and val_loss == best_loss and epoch < best_epoch:
        return True
    return False


def archive_run_if_requested(args: argparse.Namespace, run_dir: Path) -> None:
    archive_root = args.archive_results_root or os.environ.get("ARCHIVE_RESULTS_ROOT")
    if not archive_root:
        return
    destination = Path(archive_root).expanduser().resolve() / "bottleneck" / args.dataset / ARCHITECTURE / f"batch_{args.batch_size}" / args.condition / f"seed_{args.seed}"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(run_dir, destination)
        status_path = run_dir / "status.json"
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        existing["state"] = "archived"
        existing["archive_path"] = str(destination)
        existing["last_update_time"] = _utc_now()
        json_atomic_write(status_path, existing)
    except Exception as exc:
        print(f"WARNING: optional archive copy failed: {exc}", flush=True)


def create_run_config(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    data_root: str,
    class_to_idx: dict[str, int],
    num_classes: int,
    built_metadata: dict[str, Any],
    init_hash: str,
    split_manifest_relative_path: str,
    split_manifest_hash: str,
    normalization_file: Path | None,
    normalization_mean: list[float] | None,
    normalization_std: list[float] | None,
    device: torch.device,
) -> dict[str, Any]:
    split_config_path = Path(__file__).resolve().parents[1] / "data" / "splits" / args.dataset / "split_config.json"
    split_config = json.loads(split_config_path.read_text(encoding="utf-8")) if split_config_path.exists() else None
    return {
        "dataset": args.dataset,
        "pipeline": "bottleneck",
        "architecture": ARCHITECTURE,
        "depth": DEPTH,
        "condition": args.condition,
        "seed": args.seed,
        "split_seed": "independent_dataset_preparation_seed; not coupled to training seed",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "effective_epochs": args.benchmark_epochs or args.epochs,
        "lr": args.lr,
        "lr_milestones": args.lr_milestones,
        "lr_gamma": args.lr_gamma,
        "optimizer": {"name": "SGD", "momentum": MOMENTUM, "nesterov": True, "weight_decay": WEIGHT_DECAY},
        "loss": "CrossEntropyLoss",
        "pL": args.pL,
        "precision": args.precision,
        "compile": args.compile,
        "performance_mode": args.performance_mode,
        "deterministic": args.deterministic,
        "num_workers": args.num_workers,
        "data_root": data_root,
        "class_to_idx": class_to_idx,
        "num_classes": num_classes,
        "run_dir": str(run_dir),
        "shared_initial_state_dict_hash": init_hash,
        "shared_initialization_note": "For the same dataset, batch size, condition, and training seed, common trainable ResNet tensors are initialized after setting the same seed; dropout and stochastic depth add no trainable parameters.",
        "split_manifest_relative_path": split_manifest_relative_path,
        "split_manifest_hash": split_manifest_hash,
        "normalization": {
            "file": str(normalization_file) if normalization_file is not None else None,
            "sha256": file_sha256(normalization_file) if normalization_file is not None else None,
            "mean": normalization_mean,
            "std": normalization_std,
            "estimation_split": "train" if normalization_file is not None else None,
        },
        "dataset_split_config": split_config,
        "model_condition_metadata": built_metadata,
        "environment": environment_metadata(args, device),
    }




def best_effort_save_last(context: dict[str, Any], reason: str) -> None:
    """Try to write a resumable last_model.pth during controlled interruption/failure."""
    required = ["args", "run_dir", "model", "optimizer", "scheduler", "best", "dataloader_generator"]
    if not all(key in context for key in required):
        return
    try:
        args = context["args"]
        payload = make_checkpoint_payload(
            args=args,
            model=context["model"],
            optimizer=context["optimizer"],
            scheduler=context["scheduler"],
            scaler=context.get("scaler"),
            epoch=int(context.get("current_epoch", 0)),
            completed_epoch=int(context.get("completed_epoch", context.get("current_epoch", 0))),
            global_step=int(context.get("global_step", 0)),
            best=context.get("best", {"epoch": 0, "val_top1": float("-inf"), "val_loss": float("inf")}),
            split_manifest_relative_path=context.get("split_manifest_relative_path", ""),
            split_manifest_hash=context.get("split_manifest_hash", ""),
            dataloader_generator=context["dataloader_generator"],
            training_state=True,
        )
        atomic_torch_save(context["run_dir"] / "last_model.pth", payload, require_training_state=True, full_verify=False)
        print(f"Saved best-effort resumable last_model.pth after {reason}.", flush=True)
    except Exception as exc:
        print(f"WARNING: failed to save best-effort last_model.pth after {reason}: {exc}", flush=True)

def run_test_only(args: argparse.Namespace, run_dir: Path, project_root: Path) -> None:
    """Evaluate an existing best checkpoint on the test split without training."""
    config_path = run_dir / "run_config.json"
    best_path = run_dir / "best_model.pth"
    metrics_path = run_dir / "metrics.csv"
    if not config_path.exists():
        raise FileNotFoundError(f"test-only requires run_config.json: {config_path}")
    if not best_path.exists():
        raise FileNotFoundError(f"test-only requires best_model.pth: {best_path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    for name in ("dataset", "condition", "seed", "batch_size", "pL", "precision"):
        if name in run_config:
            setattr(args, name if name != "batch_size" else "batch_size", run_config[name])
    args.dataset = str(run_config.get("dataset", args.dataset))
    args.condition = str(run_config.get("condition", args.condition))
    args.seed = int(run_config.get("seed", args.seed))
    args.batch_size = int(run_config.get("batch_size", args.batch_size))
    args.pL = float(run_config.get("pL", args.pL))
    args.precision = str(run_config.get("precision", args.precision))
    args.num_workers = int(run_config.get("num_workers", args.num_workers or 0))
    data_root = args.data_root or run_config.get("data_root") or str(project_root / "data" / "processed" / args.dataset)
    normalization_file = resolve_normalization_file(project_root, args.dataset, args.normalization_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = seed_everything(args.seed, deterministic=args.deterministic, performance_mode=args.performance_mode)
    _train_dataset, _val_dataset, test_dataset, num_classes, class_to_idx = load_processed_bottleneck_datasets(
        data_root,
        normalization_file=normalization_file,
    )
    _train_loader, _val_loader, test_loader = make_bottleneck_dataloaders(
        _train_dataset,
        _val_dataset,
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        generator=generator,
    )
    built = build_bottleneck_model(
        condition=args.condition,
        seed=args.seed,
        depth=DEPTH,
        pL=args.pL,
        epochs=int(run_config.get("epochs", args.epochs)),
        batch_size=args.batch_size,
        output_dir=str(run_dir),
        num_classes=num_classes,
    )
    model = built.model.to(device)
    checkpoint = shared_validate_checkpoint_file(best_path, require_optimizer_state=False, full=True, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if metrics_has_test_row(metrics_path):
        print(f"metrics.csv already contains a test row; not appending a duplicate: {metrics_path}")
    else:
        criterion = nn.CrossEntropyLoss()
        test_loss, test_top1, test_top5 = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            precision=args.precision,
            num_classes=num_classes,
            max_batches=getattr(args, "max_test_batches", None),
        )
        f, writer = open_metrics_writer(metrics_path)
        try:
            write_metric_row(
                f,
                writer,
                {
                    "record_type": "test",
                    "epoch": run_config.get("epochs", args.epochs),
                    "test_loss": test_loss,
                    "test_top1": test_top1,
                    "test_top5": test_top5,
                    "best_epoch": checkpoint.get("epoch"),
                    "best_val_top1": checkpoint.get("best_val_top1"),
                    "best_val_loss": checkpoint.get("best_val_loss"),
                    "seed": args.seed,
                    "condition": args.condition,
                    "dataset": args.dataset,
                    "architecture": ARCHITECTURE,
                    "depth": DEPTH,
                    "batch_size": args.batch_size,
                    "precision": args.precision,
                },
            )
        finally:
            f.close()
    if not metrics_are_finite(metrics_path):
        raise RuntimeError(f"metrics.csv contains non-finite values: {metrics_path}")
    shared_update_status(
        run_dir,
        state="test_complete",
        current_epoch=int(run_config.get("epochs", args.epochs)),
        total_epochs=int(run_config.get("epochs", args.epochs)),
        global_step=None,
        best_epoch=int(checkpoint.get("epoch", 0)),
        best_validation={"top1": checkpoint.get("best_val_top1"), "loss": checkpoint.get("best_val_loss")},
        test_complete=True,
        extra={"class_to_idx_checked": class_to_idx == run_config.get("class_to_idx", class_to_idx)},
    )
    mark_done_if_valid(run_dir, require_last=True)
    print(f"Test-only evaluation complete: {run_dir}")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one bottleneck ResNet-101 atomic accuracy run.")
    parser.add_argument("--dataset", choices=SUPPORTED_BOTTLENECK_DATASETS, default="oxford102")
    parser.add_argument("--condition", choices=BOTTLENECK_CONDITIONS, default="no_sd")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr-milestones", type=str, default=None, help="Comma-separated epochs, for example 150,225.")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, required=False, default=42)
    parser.add_argument("--pL", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--output-dir", type=str, default=None, help="Exact run directory. Overrides results-root layout.")
    parser.add_argument("--active-results-root", type=str, default=None, help="Persistent active results root. Defaults to ACTIVE_RESULTS_ROOT or HPCVAULT.")
    parser.add_argument("--archive-results-root", type=str, default=None, help="Optional second copy destination after DONE.")
    parser.add_argument("--data-root", type=str, default=None, help="Processed dataset root containing train/val/test. Defaults to data/processed/<dataset>.")
    parser.add_argument("--normalization-file", type=str, default=None, help="Dataset normalization JSON. Defaults to data/splits/<dataset>/normalization.json.")
    parser.add_argument("--verify-image-contract", action=argparse.BooleanOptionalAction, default=False, help="Scan every processed image for RGB/224 compliance before training; normally handled once by verify_prepared_dataset.py.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--checkpoint-full-verify-every", type=int, default=10)
    parser.add_argument("--performance-mode", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--benchmark-epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Limit batches per train epoch for technical smoke tests only.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Limit validation batches for technical smoke tests only.")
    parser.add_argument("--max-test-batches", type=int, default=None, help="Limit test batches for technical smoke tests only.")
    parser.add_argument("--test-only", action="store_true", help="Evaluate best_model.pth on the test split and create DONE without training.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny synthetic one-epoch smoke test without disk datasets.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.lr_milestones is None or not str(args.lr_milestones).strip():
        args.lr_milestones = [max(1, int(args.epochs * 0.5)), max(1, int(args.epochs * 0.75))]
    else:
        args.lr_milestones = [int(value.strip()) for value in str(args.lr_milestones).split(",") if value.strip()]
        if not args.lr_milestones:
            raise ValueError("--lr-milestones must contain at least one epoch")
    if args.deterministic and args.performance_mode:
        raise RuntimeError("Use either --deterministic or --performance-mode, not both.")
    signal_state = _install_signal_handlers()

    project_root = Path(__file__).resolve().parents[1]
    if args.smoke_test:
        tmp = tempfile.TemporaryDirectory(prefix="bottleneck_smoke_results_")
        args.output_dir = str(Path(tmp.name) / args.dataset / args.condition / f"seed_{args.seed}")
        args.epochs = 1
        args.lr_milestones = [1]
        args.batch_size = min(args.batch_size, 2)
        args.num_workers = 0
    else:
        tmp = None

    run_dir = resolve_run_dir(args)
    ensure_persistent_writable(run_dir)
    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.csv"
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_model.pth"
    done_path = run_dir / "DONE"
    context: dict[str, Any] = {"args": args, "run_dir": run_dir}
    if done_path.exists() and not args.resume and not args.smoke_test and not args.test_only:
        print(f"DONE already exists for this run: {done_path}")
        return
    if args.test_only:
        run_test_only(args, run_dir, project_root)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader_generator = set_training_seed(args.seed, deterministic=args.deterministic, performance_mode=args.performance_mode)

    try:
        normalization_file: Path | None = None
        normalization_mean: list[float] | None = None
        normalization_std: list[float] | None = None
        if args.smoke_test:
            num_classes = 4 if args.dataset == "google4" else 6
            train_dataset = SmokeDataset(size=4, num_classes=num_classes)
            val_dataset = SmokeDataset(size=4, num_classes=num_classes)
            test_dataset = SmokeDataset(size=4, num_classes=num_classes)
            class_to_idx = {f"class_{i}": i for i in range(num_classes)}
            train_loader, val_loader, test_loader = make_bottleneck_dataloaders(
                train_dataset,
                val_dataset,
                test_dataset,
                batch_size=args.batch_size,
                num_workers=0,
                generator=dataloader_generator,
            )
            data_root = "synthetic-smoke"
        else:
            data_root = args.data_root or str(project_root / "data" / "processed" / args.dataset)
            normalization_file = resolve_normalization_file(project_root, args.dataset, args.normalization_file)
            normalization_mean, normalization_std = load_normalization_statistics(normalization_file)
            print(
                f"Using dataset normalization from {normalization_file}: "
                f"mean={normalization_mean}, std={normalization_std}"
            )
            train_dataset, val_dataset, test_dataset, num_classes, class_to_idx = load_processed_bottleneck_datasets(
                data_root,
                normalization_file=normalization_file,
                verify_image_contract=getattr(args, "verify_image_contract", False),
            )
            train_loader, val_loader, test_loader = make_bottleneck_dataloaders(
                train_dataset,
                val_dataset,
                test_dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                generator=dataloader_generator,
            )

        built = build_bottleneck_model(
            condition=args.condition,
            seed=args.seed,
            depth=DEPTH,
            pL=args.pL,
            epochs=args.epochs,
            batch_size=args.batch_size,
            output_dir=str(run_dir),
            num_classes=num_classes,
        )
        model = built.model.to(device)
        init_hash = state_dict_hash(clean_state_dict(model.state_dict()))
        optimizer = make_optimizer(model, args.lr)
        scheduler = MultiStepLR(optimizer, milestones=args.lr_milestones, gamma=args.lr_gamma)
        precision_context = create_precision_context(args.precision, device=device)
        scaler = precision_context.scaler if args.precision == "fp16" else None
        criterion = nn.CrossEntropyLoss()
        split_manifest_relative_path, split_manifest_hash = find_split_manifest(project_root, args.dataset)
        context.update({
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "scaler": scaler,
            "best": {"epoch": 0, "val_top1": float("-inf"), "val_loss": float("inf")},
            "dataloader_generator": dataloader_generator,
            "split_manifest_relative_path": split_manifest_relative_path,
            "split_manifest_hash": split_manifest_hash,
            "current_epoch": 0,
            "completed_epoch": 0,
            "global_step": 0,
        })

        start_epoch = 0
        global_step = 0
        best = {"epoch": 0, "val_top1": float("-inf"), "val_loss": float("inf")}
        if args.resume:
            if not last_path.exists():
                raise FileNotFoundError(f"--resume requested but last checkpoint is missing: {last_path}")
            checkpoint = torch_load_weights_only(last_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(scheduler_state_from_primitives(checkpoint["scheduler_state_dict"]))
            if scaler is not None and checkpoint.get("amp_scaler_state_dict"):
                scaler.load_state_dict(checkpoint["amp_scaler_state_dict"])
            start_epoch = int(checkpoint["completed_epoch"])
            global_step = int(checkpoint["global_step"])
            best = dict(checkpoint.get("current_best_metrics", checkpoint.get("current_best", best)))
            restore_rng_states(checkpoint, dataloader_generator)
            context.update({"best": best, "current_epoch": start_epoch, "completed_epoch": start_epoch, "global_step": global_step})

        if args.compile:
            model = torch.compile(model)
            context["model"] = model

        run_config = create_run_config(
            args=args,
            run_dir=run_dir,
            data_root=data_root,
            class_to_idx=class_to_idx,
            num_classes=num_classes,
            built_metadata={
                "condition": built.condition,
                "stochastic_depth_mode": built.stochastic_depth_mode,
                "uses_stochastic_depth": built.uses_stochastic_depth,
                "uses_residual_dropout": built.uses_residual_dropout,
                "pL_semantics": built.pL_semantics,
            },
            init_hash=init_hash,
            split_manifest_relative_path=split_manifest_relative_path,
            split_manifest_hash=split_manifest_hash,
            normalization_file=normalization_file,
            normalization_mean=normalization_mean,
            normalization_std=normalization_std,
            device=device,
        )
        json_atomic_write(run_dir / "run_config.json", run_config)
        json_atomic_write(status_path, status_payload(args, run_dir, "running", current_epoch=start_epoch, global_step=global_step, best_epoch=best["epoch"], best_val_top1=best["val_top1"], best_val_loss=best["val_loss"]))

        effective_epochs = args.benchmark_epochs or args.epochs
        previous_cumulative = last_cumulative_training_time(metrics_path) if args.resume else 0.0
        train_start = time.time()
        benchmark_validation_times: list[float] = []
        benchmark_checkpoint_times: list[float] = []
        metrics_file, metrics_writer = open_metrics_writer(metrics_path)
        try:
            for epoch in range(start_epoch + 1, effective_epochs + 1):
                epoch_start = time.time()
                epoch_lr = optimizer.param_groups[0]["lr"]
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                train_loss, train_top1, train_top5, steps = run_train_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    scaler=scaler,
                    device=device,
                    precision=args.precision,
                    num_classes=num_classes,
                    signal_state=signal_state,
                    max_batches=getattr(args, "max_train_batches", None),
                )
                global_step += steps
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                validation_start = time.perf_counter()
                val_loss, val_top1, val_top5 = evaluate(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    precision=args.precision,
                    num_classes=num_classes,
                    max_batches=getattr(args, "max_val_batches", None),
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                benchmark_validation_times.append(time.perf_counter() - validation_start)
                scheduler.step()
                epoch_time = time.time() - epoch_start
                cumulative = previous_cumulative + (time.time() - train_start)
                processed_train_samples = min(len(train_dataset), steps * args.batch_size)
                samples_per_second = processed_train_samples / epoch_time if epoch_time > 0 else 0.0

                if is_better(val_top1, val_loss, epoch, best):
                    best = {"epoch": epoch, "val_top1": val_top1, "val_loss": val_loss}
                    best_payload = make_checkpoint_payload(
                        args=args,
                        model=model,
                        optimizer=None,
                        scheduler=None,
                        scaler=None,
                        epoch=epoch,
                        completed_epoch=epoch,
                        global_step=global_step,
                        best=best,
                        split_manifest_relative_path=split_manifest_relative_path,
                        split_manifest_hash=split_manifest_hash,
                        dataloader_generator=dataloader_generator,
                        training_state=False,
                    )
                    checkpoint_start = time.perf_counter()
                    atomic_torch_save(best_path, best_payload, require_training_state=False, full_verify=True)
                    benchmark_checkpoint_times.append(time.perf_counter() - checkpoint_start)

                write_metric_row(
                    metrics_file,
                    metrics_writer,
                    {
                        "record_type": "epoch",
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "train_top1": train_top1,
                        "train_top5": train_top5,
                        "val_loss": val_loss,
                        "val_top1": val_top1,
                        "val_top5": val_top5,
                        "learning_rate": epoch_lr,
                        "epoch_time_seconds": epoch_time,
                        "cumulative_training_time_seconds": cumulative,
                        "samples_per_second": samples_per_second,
                        "best_epoch": best["epoch"],
                        "best_val_top1": best["val_top1"],
                        "best_val_loss": best["val_loss"],
                        "seed": args.seed,
                        "condition": args.condition,
                        "dataset": args.dataset,
                        "architecture": ARCHITECTURE,
                        "depth": DEPTH,
                        "batch_size": args.batch_size,
                        "precision": args.precision,
                    },
                )

                should_full_verify = args.checkpoint_full_verify_every > 0 and epoch % args.checkpoint_full_verify_every == 0
                if epoch % max(1, args.checkpoint_every) == 0 or epoch == effective_epochs or signal_state.should_stop:
                    last_payload = make_checkpoint_payload(
                        args=args,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        completed_epoch=epoch,
                        global_step=global_step,
                        best=best,
                        split_manifest_relative_path=split_manifest_relative_path,
                        split_manifest_hash=split_manifest_hash,
                        dataloader_generator=dataloader_generator,
                        training_state=True,
                    )
                    checkpoint_start = time.perf_counter()
                    atomic_torch_save(last_path, last_payload, require_training_state=True, full_verify=should_full_verify or epoch == effective_epochs)
                    benchmark_checkpoint_times.append(time.perf_counter() - checkpoint_start)

                context.update({"best": best, "current_epoch": epoch, "completed_epoch": epoch, "global_step": global_step})
                json_atomic_write(
                    status_path,
                    status_payload(args, run_dir, "running", current_epoch=epoch, global_step=global_step, best_epoch=best["epoch"], best_val_top1=best["val_top1"], best_val_loss=best["val_loss"]),
                )
                print(
                    f"Epoch {epoch}/{effective_epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                    f"train_top1={train_top1:.2f} val_top1={val_top1:.2f} best_epoch={best['epoch']} "
                    f"time={epoch_time:.2f}s samples/s={samples_per_second:.2f}",
                    flush=True,
                )

                if signal_state.should_stop:
                    json_atomic_write(
                        status_path,
                        status_payload(
                            args,
                            run_dir,
                            "interrupted",
                            current_epoch=epoch,
                            global_step=global_step,
                            interruption_reason=signal_state.reason,
                            best_epoch=best["epoch"],
                            best_val_top1=best["val_top1"],
                            best_val_loss=best["val_loss"],
                        ),
                    )
                    return
        finally:
            metrics_file.close()

        if args.benchmark_epochs:
            total = time.time() - train_start
            seconds_per_epoch = total / max(1, args.benchmark_epochs)
            projected = seconds_per_epoch * args.epochs
            peak_memory = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
            checkpoint_size = last_path.stat().st_size if last_path.exists() else 0
            print(f"Benchmark seconds_per_epoch={seconds_per_epoch:.3f}")
            print(f"Benchmark projected_{args.epochs}_epoch_runtime_seconds={projected:.3f}")
            print(f"Benchmark peak_cuda_memory_bytes={peak_memory}")
            print(f"Benchmark samples_per_second={samples_per_second:.3f}")
            print(f"Benchmark checkpoint_size_bytes={checkpoint_size}")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            test_start = time.perf_counter()
            technical_test_loss, technical_test_top1, technical_test_top5 = evaluate(
                model=model,
                loader=test_loader,
                criterion=criterion,
                device=device,
                precision=args.precision,
                num_classes=num_classes,
                max_batches=getattr(args, "max_test_batches", None),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            test_seconds = time.perf_counter() - test_start
            finite_values = [train_loss, val_loss, technical_test_loss, train_top1, val_top1, technical_test_top1]
            finite_metrics = all(math.isfinite(float(value)) for value in finite_values)
            benchmark_report = {
                "benchmark_only": True,
                "epochs_completed": args.benchmark_epochs,
                "seconds_per_epoch": seconds_per_epoch,
                "projected_300_epoch_runtime_seconds": seconds_per_epoch * 300,
                "peak_cuda_memory_bytes": peak_memory,
                "samples_per_second": samples_per_second,
                "validation_time_seconds_total": sum(benchmark_validation_times),
                "validation_time_seconds_mean": sum(benchmark_validation_times) / len(benchmark_validation_times),
                "checkpoint_save_time_seconds_total": sum(benchmark_checkpoint_times),
                "checkpoint_size_bytes": checkpoint_size,
                "test_time_seconds": test_seconds,
                "technical_test_metrics": {"loss": technical_test_loss, "top1": technical_test_top1, "top5": technical_test_top5},
                "finite_metrics": finite_metrics,
                "output_directory": str(run_dir),
                "output_directory_persistent_check": run_dir.exists() and os.access(run_dir, os.W_OK),
                "precision": args.precision,
            }
            json_atomic_write(run_dir / "benchmark_report.json", benchmark_report)
            print(f"Benchmark validation_time_seconds_total={benchmark_report['validation_time_seconds_total']:.3f}")
            print(f"Benchmark checkpoint_save_time_seconds_total={benchmark_report['checkpoint_save_time_seconds_total']:.3f}")
            print(f"Benchmark technical_test_time_seconds={test_seconds:.3f}")
            print(f"Benchmark finite_metrics={finite_metrics}")
            if projected > 19 * 3600:
                print("WARNING: projected runtime is close to the 20-hour wall-time used by the current working repository script; plan to resume in a later job.")
            json_atomic_write(status_path, status_payload(args, run_dir, "interrupted", current_epoch=effective_epochs, global_step=global_step, best_epoch=best["epoch"], best_val_top1=best["val_top1"], best_val_loss=best["val_loss"], benchmark_only=True, interruption_reason="benchmark_completed"))
            return

        validate_checkpoint_structure(best_path, require_training_state=False)
        best_checkpoint = torch_load_weights_only(best_path, map_location=device)
        unwrap_model(model).load_state_dict(best_checkpoint["model_state_dict"])
        test_loss, test_top1, test_top5 = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            precision=args.precision,
            num_classes=num_classes,
            max_batches=getattr(args, "max_test_batches", None),
        )
        metrics_file, metrics_writer = open_metrics_writer(metrics_path)
        try:
            write_metric_row(
                metrics_file,
                metrics_writer,
                {
                    "record_type": "test",
                    "epoch": effective_epochs,
                    "test_loss": test_loss,
                    "test_top1": test_top1,
                    "test_top5": test_top5,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "best_epoch": best["epoch"],
                    "best_val_top1": best["val_top1"],
                    "best_val_loss": best["val_loss"],
                    "seed": args.seed,
                    "condition": args.condition,
                    "dataset": args.dataset,
                    "architecture": ARCHITECTURE,
                    "depth": DEPTH,
                    "batch_size": args.batch_size,
                    "precision": args.precision,
                },
            )
        finally:
            metrics_file.close()
        ensure_no_nan_metrics(metrics_path)
        validate_checkpoint_structure(last_path, require_training_state=True)
        required = [metrics_path, run_dir / "run_config.json", status_path, best_path, last_path]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"Cannot create DONE; required files are missing: {missing}")
        json_atomic_write(
            status_path,
            status_payload(
                args,
                run_dir,
                "test_complete",
                current_epoch=effective_epochs,
                global_step=global_step,
                best_epoch=best["epoch"],
                best_val_top1=best["val_top1"],
                best_val_loss=best["val_loss"],
                test_complete=True,
                test_loss=test_loss,
                test_top1=test_top1,
                test_top5=test_top5,
            ),
        )
        mark_done_if_valid(run_dir, require_last=True)
        archive_run_if_requested(args, run_dir)
        print(f"Run complete: {run_dir}", flush=True)
    except KeyboardInterrupt:
        _TERMINATION_REQUEST["reason"] = "KeyboardInterrupt"
        best_effort_save_last(context, "KeyboardInterrupt")
        json_atomic_write(status_path, status_payload(args, run_dir, "interrupted", interruption_reason="KeyboardInterrupt"))
        raise
    except Exception as exc:
        best_effort_save_last(context, type(exc).__name__)
        json_atomic_write(
            status_path,
            status_payload(
                args,
                run_dir,
                "failed",
                error_type=type(exc).__name__,
                error_message=str(exc),
                traceback=traceback.format_exc(),
            ),
        )
        raise
    finally:
        if args.smoke_test and tmp is not None:
            print(f"Smoke artifacts were written under: {args.output_dir}")
            tmp.cleanup()


if __name__ == "__main__":
    main()
