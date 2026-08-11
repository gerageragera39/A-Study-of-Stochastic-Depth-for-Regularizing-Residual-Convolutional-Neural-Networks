"""Model factory for bottleneck ResNet accuracy experiments.

The factory preserves the stochastic-depth and residual-dropout model
implementations while exposing one condition selector for the new atomic
training entry point.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from .resnet_bottleneck_model import BottleneckModelConfig, ResNetBottleneck
from dropout.bottleneck_dropout.resnet_bottleneck_dropout_model import (
    BottleneckDropoutModelConfig,
    ResNetBottleneckDropout,
)

BottleneckCondition = Literal["no_sd", "sd_per_batch", "sd_per_sample", "dropout"]
BOTTLENECK_CONDITIONS: tuple[str, ...] = ("no_sd", "sd_per_batch", "sd_per_sample", "dropout")


def _seed_all_for_initialization(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class BuiltModel:
    """Constructed model plus explicit metadata for run_config.json."""

    model: nn.Module
    condition: str
    stochastic_depth_mode: str
    uses_stochastic_depth: bool
    uses_residual_dropout: bool
    pL_semantics: str


def build_bottleneck_model(
    *,
    condition: BottleneckCondition,
    seed: int,
    depth: int,
    pL: float,
    epochs: int,
    batch_size: int,
    output_dir: str,
    num_classes: int,
) -> BuiltModel:
    """Build one ResNet bottleneck model for exactly one experiment condition."""
    if condition not in BOTTLENECK_CONDITIONS:
        raise ValueError(f"Unsupported condition {condition!r}; expected one of {BOTTLENECK_CONDITIONS}.")
    _seed_all_for_initialization(seed)

    if condition == "dropout":
        config = BottleneckDropoutModelConfig(
            seed=seed,
            depth=depth,
            pL=pL,
            epochs=epochs,
            batch_size=batch_size,
            output_dir=output_dir,
        )
        return BuiltModel(
            model=ResNetBottleneckDropout(config, num_classes=num_classes),
            condition=condition,
            stochastic_depth_mode="none",
            uses_stochastic_depth=False,
            uses_residual_dropout=True,
            pL_semantics="residual-dropout schedule: drop_rate_l=(l/L)*(1-pL), l=1,...,L",
        )

    mode = {
        "no_sd": "none",
        "sd_per_batch": "per_batch",
        "sd_per_sample": "per_sample",
    }[condition]
    config = BottleneckModelConfig(
        seed=seed,
        depth=depth,
        sd_on=condition != "no_sd",
        final_survival_prob=pL if condition != "no_sd" else 1.0,
        epochs=epochs,
        batch_size=batch_size,
        output_dir=output_dir,
        stochastic_depth_mode=mode,
    )
    return BuiltModel(
        model=ResNetBottleneck(config, num_classes=num_classes),
        condition=condition,
        stochastic_depth_mode=mode,
        uses_stochastic_depth=condition != "no_sd",
        uses_residual_dropout=False,
        pL_semantics="stochastic-depth schedule: survival_prob_l=1-(l/L)*(1-pL), l=1,...,L",
    )
