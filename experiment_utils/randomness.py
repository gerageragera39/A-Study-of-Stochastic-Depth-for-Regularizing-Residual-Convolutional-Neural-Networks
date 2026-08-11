"""Seed, RNG, DataLoader worker, and initialization hashing helpers."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Iterable

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = False, performance_mode: bool = False) -> torch.Generator:
    """Seed Python, NumPy, PyTorch CPU/CUDA and return a DataLoader generator.

    The returned generator should be passed to DataLoader(generator=...) so data
    ordering does not depend on stochastic depth or dropout RNG consumption.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = bool(performance_mode and not deterministic)
    torch.backends.cudnn.deterministic = bool(deterministic)
    try:
        torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(bool(deterministic))

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def dataloader_worker_init_fn(worker_id: int) -> None:
    """Seed worker-local Python and NumPy RNGs from PyTorch's worker seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _numpy_state_to_primitives(state: tuple[Any, ...]) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached_gaussian = state
    return {
        "name": name,
        "keys": keys.tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _numpy_state_from_primitives(state: dict[str, Any]) -> tuple[Any, ...]:
    return (
        state["name"],
        np.asarray(state["keys"], dtype=np.uint32),
        int(state["pos"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )


def capture_rng_state(dataloader_generator: torch.Generator | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_random_state": _numpy_state_to_primitives(np.random.get_state()),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if dataloader_generator is not None:
        payload["dataloader_generator_state"] = dataloader_generator.get_state()
    return payload


def restore_rng_state(state: dict[str, Any], dataloader_generator: torch.Generator | None = None) -> None:
    if "python_random_state" in state and state["python_random_state"] is not None:
        random.setstate(state["python_random_state"])
    if "numpy_random_state" in state and state["numpy_random_state"] is not None:
        np.random.set_state(_numpy_state_from_primitives(state["numpy_random_state"]))
    if "torch_cpu_rng_state" in state and state["torch_cpu_rng_state"] is not None:
        torch.set_rng_state(state["torch_cpu_rng_state"])
    if torch.cuda.is_available() and state.get("torch_cuda_rng_states") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda_rng_states"])
    if dataloader_generator is not None and state.get("dataloader_generator_state") is not None:
        dataloader_generator.set_state(state["dataloader_generator_state"])


def hash_shared_parameters(
    model: torch.nn.Module,
    *,
    exclude_names: Iterable[str] = (),
    include_trainable_only: bool = True,
) -> str:
    """Hash parameter names/shapes/values to compare condition initialization."""
    excluded = tuple(exclude_names)
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        if excluded and any(name == item or name.startswith(f"{item}.") for item in excluded):
            continue
        if include_trainable_only and not param.requires_grad:
            continue
        tensor = param.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
