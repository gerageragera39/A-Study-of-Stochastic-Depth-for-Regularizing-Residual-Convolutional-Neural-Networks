"""Precision, autocast, and GradScaler selection helpers."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class PrecisionContext:
    precision: str
    autocast_dtype: torch.dtype | None
    scaler: Any
    enabled: bool

    def autocast(self, device_type: str):
        if not self.enabled or self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device_type, dtype=self.autocast_dtype)


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def create_precision_context(precision: str, *, device: torch.device | str | None = None) -> PrecisionContext:
    precision = precision.lower()
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be one of: fp32, bf16, fp16")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    cuda_enabled = device.type == "cuda"
    if precision == "fp32" or not cuda_enabled:
        return PrecisionContext(precision=precision, autocast_dtype=None, scaler=_make_grad_scaler(False), enabled=False)
    if precision == "bf16":
        return PrecisionContext(precision=precision, autocast_dtype=torch.bfloat16, scaler=_make_grad_scaler(False), enabled=True)
    return PrecisionContext(precision=precision, autocast_dtype=torch.float16, scaler=_make_grad_scaler(True), enabled=True)
