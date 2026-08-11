"""Gradient-flow diagnostics for CIFAR stochastic-depth experiments."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn


_EPS = 1e-12


def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    """Return the original model when a torch.compile wrapper is present."""
    return getattr(model, "_orig_mod", model)


def iter_residual_blocks(model: nn.Module) -> Iterable[tuple[int, nn.Module]]:
    """Yield residual blocks from model.layers with stable integer indices."""
    base = unwrap_compiled_model(model)
    layers = getattr(base, "layers", [])
    for fallback_index, block in enumerate(layers):
        block_index = int(getattr(block, "block_index", fallback_index))
        yield block_index, block


def _tensor_l2_norm(tensor: torch.Tensor | None) -> float:
    if tensor is None:
        return float("nan")
    return float(torch.linalg.vector_norm(tensor.detach().float()).cpu().item())


def _parameters_l2_norm(parameters: Iterable[torch.nn.Parameter], attr: str | None = None) -> float:
    total = 0.0
    seen = False
    for param in parameters:
        tensor = getattr(param, attr) if attr else param
        if tensor is None:
            continue
        seen = True
        value = torch.linalg.vector_norm(tensor.detach().float()).cpu().item()
        total += float(value * value)
    return math.sqrt(total) if seen else float("nan")


def parameter_grad_norms_by_block(model: nn.Module) -> dict[int, float]:
    """Compute parameter-gradient L2 norm for each residual block."""
    return {block_index: _parameters_l2_norm(block.parameters(), attr="grad") for block_index, block in iter_residual_blocks(model)}


def update_to_weight_ratio_by_block(model: nn.Module, optimizer=None, current_lr: float | None = None) -> dict[int, float]:
    """Approximate update-to-weight ratio per residual block using lr * ||grad|| / ||weight||."""
    if current_lr is None:
        current_lr = 0.0
        if optimizer is not None and optimizer.param_groups:
            current_lr = float(optimizer.param_groups[0].get("lr", 0.0))
    ratios: dict[int, float] = {}
    for block_index, block in iter_residual_blocks(model):
        grad_norm = _parameters_l2_norm(block.parameters(), attr="grad")
        weight_norm = _parameters_l2_norm(block.parameters())
        if not np.isfinite(grad_norm) or not np.isfinite(weight_norm) or weight_norm <= 0:
            ratios[block_index] = float("nan")
        else:
            ratios[block_index] = float(abs(current_lr) * grad_norm / max(weight_norm, _EPS))
    return ratios


class BackwardSignalMonitor:
    """Record activation-gradient norms from residual-block backward hooks."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.records: dict[int, dict[str, float]] = {}
        self.handles = []
        self.enabled = False

    def __enter__(self):
        self.register()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def register(self) -> None:
        if self.enabled:
            return
        self.records.clear()
        try:
            for block_index, block in iter_residual_blocks(self.model):
                handle = block.register_full_backward_hook(self._make_hook(block_index))
                self.handles.append(handle)
            self.enabled = True
        except Exception as exc:  # pragma: no cover - defensive for compiled graphs
            print(f"WARNING: Could not register backward hooks; continuing with parameter gradients only. Reason: {exc}")
            self.close()

    def _make_hook(self, block_index: int):
        def hook(module, grad_input, grad_output):
            del module
            try:
                grad_input_norm = self._norm_from_tuple(grad_input)
                grad_output_norm = self._norm_from_tuple(grad_output)
                self.records[block_index] = {
                    "grad_input_norm": grad_input_norm,
                    "grad_output_norm": grad_output_norm,
                }
            except Exception as exc:  # pragma: no cover - defensive hook path
                print(f"WARNING: Backward hook failed for block {block_index}; reason: {exc}")
        return hook

    @staticmethod
    def _norm_from_tuple(values) -> float:
        total = 0.0
        seen = False
        for value in values:
            if torch.is_tensor(value):
                seen = True
                norm = torch.linalg.vector_norm(value.detach().float()).cpu().item()
                total += float(norm * norm)
        return math.sqrt(total) if seen else float("nan")

    def pop_records(self) -> dict[int, dict[str, float]]:
        records = dict(self.records)
        self.records.clear()
        return records

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.enabled = False


def summarize_gradient_profile(block_rows: list[dict]) -> dict[str, float]:
    """Summarize per-block gradient diagnostics for one logged step."""
    grad_norms = np.asarray([row.get("param_grad_norm", np.nan) for row in block_rows], dtype=np.float64)
    ratios = np.asarray([row.get("update_to_weight_ratio", np.nan) for row in block_rows], dtype=np.float64)
    finite_grads = grad_norms[np.isfinite(grad_norms)]
    finite_ratios = ratios[np.isfinite(ratios)]
    if finite_grads.size == 0:
        return {
            "mean_param_grad_norm": float("nan"),
            "std_param_grad_norm": float("nan"),
            "min_param_grad_norm": float("nan"),
            "max_param_grad_norm": float("nan"),
            "early_to_late_grad_ratio": float("nan"),
            "mean_update_to_weight_ratio": float(np.nanmean(finite_ratios)) if finite_ratios.size else float("nan"),
            "grad_profile_cv": float("nan"),
        }
    ordered = np.asarray([row.get("param_grad_norm", np.nan) for row in sorted(block_rows, key=lambda r: r["block_index"])], dtype=np.float64)
    third = max(1, len(ordered) // 3)
    early = ordered[:third]
    late = ordered[-third:]
    early_mean = np.nanmean(early)
    late_mean = np.nanmean(late)
    mean_grad = float(np.nanmean(finite_grads))
    std_grad = float(np.nanstd(finite_grads))
    return {
        "mean_param_grad_norm": mean_grad,
        "std_param_grad_norm": std_grad,
        "min_param_grad_norm": float(np.nanmin(finite_grads)),
        "max_param_grad_norm": float(np.nanmax(finite_grads)),
        "early_to_late_grad_ratio": float(early_mean / max(late_mean, _EPS)) if np.isfinite(early_mean) and np.isfinite(late_mean) else float("nan"),
        "mean_update_to_weight_ratio": float(np.nanmean(finite_ratios)) if finite_ratios.size else float("nan"),
        "grad_profile_cv": float(std_grad / max(mean_grad, _EPS)),
    }
