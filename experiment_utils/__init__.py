"""Shared helpers for stochastic-depth experiment pipelines.

This package is intentionally architecture-neutral. CIFAR and bottleneck
training code can reuse these utilities without sharing model/training loops.
"""

from .checkpoints import (
    CheckpointValidationError,
    atomic_torch_save,
    clean_state_dict_prefixes,
    has_forbidden_state_dict_prefixes,
    load_weights_only,
    validate_checkpoint_file,
    validate_checkpoint_structure,
)
from .env import collect_environment_metadata, file_sha256, git_commit_hash
from .metrics import METRICS_FIELDS, append_metrics_row, ensure_metrics_file, last_cumulative_training_time, metrics_are_finite
from .precision import PrecisionContext, create_precision_context
from .randomness import (
    capture_rng_state,
    dataloader_worker_init_fn,
    hash_shared_parameters,
    restore_rng_state,
    seed_everything,
)
from .signals import SignalHandlerState, install_signal_handlers
from .status import VALID_STATES, mark_done_if_valid, update_status
from .timing import CudaTimer, cuda_peak_memory_mb, cuda_synchronize_if_available

__all__ = [
    "CheckpointValidationError",
    "PrecisionContext",
    "SignalHandlerState",
    "VALID_STATES",
    "METRICS_FIELDS",
    "append_metrics_row",
    "atomic_torch_save",
    "capture_rng_state",
    "clean_state_dict_prefixes",
    "collect_environment_metadata",
    "create_precision_context",
    "cuda_peak_memory_mb",
    "cuda_synchronize_if_available",
    "dataloader_worker_init_fn",
    "ensure_metrics_file",
    "file_sha256",
    "git_commit_hash",
    "has_forbidden_state_dict_prefixes",
    "hash_shared_parameters",
    "install_signal_handlers",
    "last_cumulative_training_time",
    "load_weights_only",
    "mark_done_if_valid",
    "metrics_are_finite",
    "restore_rng_state",
    "seed_everything",
    "update_status",
    "validate_checkpoint_file",
    "validate_checkpoint_structure",
]
