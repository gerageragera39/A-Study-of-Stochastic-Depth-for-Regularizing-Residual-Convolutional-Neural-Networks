"""Safe checkpoint serialization and validation helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch

from .io import ensure_parent, fsync_directory

FORBIDDEN_STATE_DICT_PREFIXES = ("_orig_mod.", "module.")


class CheckpointValidationError(ValueError):
    """Raised when a checkpoint violates the simple-dictionary contract."""


def has_forbidden_state_dict_prefixes(state_dict: Mapping[str, Any]) -> bool:
    return any(str(key).startswith(FORBIDDEN_STATE_DICT_PREFIXES) for key in state_dict.keys())


def clean_state_dict_prefixes(state_dict: Mapping[str, Any], *, reject_orig_mod: bool = True) -> dict[str, Any]:
    """Return a copy without DataParallel/compile prefixes.

    By default `_orig_mod.` is rejected instead of silently stripped because final
    thesis runs should not use torch.compile. `module.` is stripped for loading
    legacy DataParallel checkpoints.
    """
    cleaned: dict[str, Any] = {}
    for raw_key, value in state_dict.items():
        key = str(raw_key)
        if key.startswith("_orig_mod."):
            if reject_orig_mod:
                raise CheckpointValidationError("state_dict contains forbidden torch.compile _orig_mod. prefix")
            key = key[len("_orig_mod.") :]
        if key.startswith("module."):
            key = key[len("module.") :]
        if key in cleaned:
            raise CheckpointValidationError(f"duplicate state_dict key after prefix cleanup: {key}")
        cleaned[key] = value
    return cleaned


def _is_primitive_safe(obj: Any, path: str = "checkpoint") -> None:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return
    if isinstance(obj, torch.Tensor):
        return
    if isinstance(obj, (list, tuple)):
        for index, item in enumerate(obj):
            _is_primitive_safe(item, f"{path}[{index}]")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, (str, int, float, bool)):
                raise CheckpointValidationError(f"unsafe key type at {path}: {type(key)!r}")
            _is_primitive_safe(value, f"{path}.{key}")
        return
    raise CheckpointValidationError(f"unsafe object type at {path}: {type(obj)!r}")


def validate_checkpoint_structure(
    checkpoint: Mapping[str, Any],
    *,
    require_optimizer_state: bool = False,
    full: bool = False,
) -> None:
    if not isinstance(checkpoint, dict):
        raise CheckpointValidationError("checkpoint must be a plain dictionary")
    required = {
        "format_version",
        "model_state_dict",
        "epoch",
        "condition",
        "dataset",
        "architecture",
        "depth",
        "seed",
        "batch_size",
        "best_val_top1",
        "best_val_loss",
        "primitive_optimizer_metadata",
        "precision",
        "split_manifest_relative_path",
        "split_manifest_hash",
        "git_commit_hash",
    }
    if require_optimizer_state:
        required.update({
            "optimizer_state_dict",
            "scheduler_state_dict",
            "global_step",
            "completed_epoch",
            "current_best_metrics",
        })
    missing = sorted(key for key in required if key not in checkpoint)
    if missing:
        raise CheckpointValidationError(f"checkpoint missing required fields: {missing}")
    model_state = checkpoint["model_state_dict"]
    if not isinstance(model_state, dict):
        raise CheckpointValidationError("model_state_dict must be a dictionary")
    if has_forbidden_state_dict_prefixes(model_state):
        raise CheckpointValidationError("model_state_dict contains module. or _orig_mod. prefixes")
    if full:
        _is_primitive_safe(checkpoint)


def load_weights_only(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict):
        raise CheckpointValidationError("weights_only load did not return a dictionary")
    return payload


def validate_checkpoint_file(
    path: str | Path,
    *,
    require_optimizer_state: bool = False,
    full: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = load_weights_only(path, map_location=map_location)
    validate_checkpoint_structure(payload, require_optimizer_state=require_optimizer_state, full=full)
    return payload


def atomic_torch_save(
    checkpoint: Mapping[str, Any],
    path: str | Path,
    *,
    require_optimizer_state: bool = False,
    full_validation: bool = True,
) -> Path:
    """Atomically save a simple checkpoint and verify it with weights_only=True."""
    validate_checkpoint_structure(checkpoint, require_optimizer_state=require_optimizer_state, full=full_validation)
    target = ensure_parent(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        torch.save(dict(checkpoint), tmp_name)
        validate_checkpoint_file(tmp_name, require_optimizer_state=require_optimizer_state, full=full_validation)
        os.replace(tmp_name, target)
        fsync_directory(target.parent)
        return target
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
