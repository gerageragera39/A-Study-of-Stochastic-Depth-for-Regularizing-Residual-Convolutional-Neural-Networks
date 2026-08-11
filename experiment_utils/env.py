"""Environment and hash helpers for reproducible run metadata."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def git_commit_hash(repo_root: str | Path = ".") -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment_metadata(
    *,
    precision: str,
    compile_enabled: bool,
    deterministic: bool,
    performance_mode: bool,
    num_workers: int,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    import torch

    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except Exception:
        torchvision_version = None

    cuda_available = torch.cuda.is_available()
    gpu_names = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            gpu_names.append(torch.cuda.get_device_name(index))

    slurm_keys = [
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_NAME",
        "SLURM_CPUS_PER_TASK",
        "SLURM_NTASKS",
        "SLURM_NODELIST",
    ]
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision_version,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu_names": gpu_names,
        "precision": precision,
        "compile_enabled": bool(compile_enabled),
        "deterministic": bool(deterministic),
        "performance_mode": bool(performance_mode),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "num_workers": int(num_workers),
        "slurm": {key: os.environ.get(key) for key in slurm_keys if os.environ.get(key) is not None},
        "git_commit_hash": git_commit_hash(repo_root),
    }
