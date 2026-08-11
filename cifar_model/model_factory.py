"""Model factory for CIFAR-100 accuracy experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from experiment_utils import hash_shared_parameters as eu_hash_shared_parameters

from .resnet_cifar_model import ModelConfig, ResNetCIFAR
from dropout.cifar_dropout.resnet_cifar_dropout_model import DropoutModelConfig, ResNetCIFARDropout

CIFAR_CONDITIONS = ("no_sd", "sd_per_batch", "sd_per_sample", "dropout")
CIFARCondition = Literal["no_sd", "sd_per_batch", "sd_per_sample", "dropout"]


@dataclass(frozen=True)
class CIFARModelSpec:
    """Primitive model metadata persisted in run configs and checkpoints."""

    condition: str
    architecture: str = "resnet110"
    depth: int = 110
    num_classes: int = 100
    pL: float = 0.5
    stochastic_depth_mode: str = "none"
    residual_dropout_schedule: str | None = None


def _seed_all_for_initialization(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_cifar_model(
    *,
    condition: str,
    seed: int,
    depth: int = 110,
    pL: float = 0.5,
    num_classes: int = 100,
) -> nn.Module:
    """Build one CIFAR model condition with deterministic initialization.

    The same seed is used immediately before constructing every condition so the
    shared ResNet weights start from identical values. Stochastic-depth and
    residual-dropout conditions do not add trainable parameters.
    """
    if condition not in CIFAR_CONDITIONS:
        raise ValueError(f"Unsupported CIFAR condition: {condition}. Expected one of {CIFAR_CONDITIONS}.")
    _seed_all_for_initialization(seed)
    if condition == "dropout":
        config = DropoutModelConfig(seed=seed, depth=depth, pL=pL, epochs=0, batch_size=0, output_dir="")
        return ResNetCIFARDropout(config, num_classes=num_classes)

    mode = {
        "no_sd": "none",
        "sd_per_batch": "per_batch",
        "sd_per_sample": "per_sample",
    }[condition]
    config = ModelConfig(
        seed=seed,
        depth=depth,
        sd_on=condition != "no_sd",
        final_survival_prob=pL if condition != "no_sd" else 1.0,
        epochs=0,
        batch_size=0,
        output_dir="",
        stochastic_depth_mode=mode,
    )
    return ResNetCIFAR(config, num_classes=num_classes)


def describe_cifar_model(condition: str, depth: int, pL: float, num_classes: int = 100) -> CIFARModelSpec:
    """Return primitive metadata for a CIFAR condition."""
    if condition == "dropout":
        return CIFARModelSpec(
            condition=condition,
            depth=depth,
            num_classes=num_classes,
            pL=pL,
            stochastic_depth_mode="none",
            residual_dropout_schedule="drop_rate_l=(l/L)*(1-pL), l=1,...,L",
        )
    return CIFARModelSpec(
        condition=condition,
        depth=depth,
        num_classes=num_classes,
        pL=1.0 if condition == "no_sd" else pL,
        stochastic_depth_mode={"no_sd": "none", "sd_per_batch": "per_batch", "sd_per_sample": "per_sample"}[condition],
    )


def shared_parameter_hash(model: nn.Module) -> str:
    """Hash trainable tensors shared by all CIFAR conditions."""
    return eu_hash_shared_parameters(model)
