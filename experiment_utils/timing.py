"""CUDA-aware timing helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch


def cuda_synchronize_if_available() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_peak_memory_mb(device: torch.device | str | None = None) -> float | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        device = torch.device("cuda")
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


@dataclass
class CudaTimer:
    """Wall timer that synchronizes CUDA around measured sections."""

    start_time: float | None = None
    elapsed_seconds: float = 0.0

    def __enter__(self) -> "CudaTimer":
        cuda_synchronize_if_available()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        cuda_synchronize_if_available()
        if self.start_time is not None:
            self.elapsed_seconds = time.perf_counter() - self.start_time
