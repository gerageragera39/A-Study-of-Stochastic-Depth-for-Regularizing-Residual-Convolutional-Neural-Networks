"""ResNet models for CIFAR-100 stochastic-depth bias-variance experiments.

Survival probabilities use ``survival_prob_l = 1 - (l / L) * (1 - pL)``, where
``l`` is one-based from 1 to ``L``.  For zero-based Python indices,
``l = block_idx + 1``.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


StochasticDepthMode = Literal["none", "per_batch", "per_sample"]


@dataclass
class ModelConfig:
    """Configuration for a CIFAR pre-activation ResNet experiment."""

    seed: int
    depth: int
    sd_on: bool
    final_survival_prob: float
    epochs: int
    batch_size: int
    output_dir: str
    stochastic_depth_mode: StochasticDepthMode = "per_sample"
    test_split: float = 0.1

    def __post_init__(self) -> None:
        if (self.depth - 2) % 6 != 0:
            raise ValueError("Depth must satisfy (depth - 2) % 6 == 0, e.g. 20, 32, 44, 56, or 110.")
        if self.stochastic_depth_mode not in {"none", "per_batch", "per_sample"}:
            raise ValueError("stochastic_depth_mode must be one of: none, per_batch, per_sample.")
        if not 0.0 < self.final_survival_prob <= 1.0:
            raise ValueError("final_survival_prob must be in the interval (0, 1].")
        if not self.sd_on:
            self.stochastic_depth_mode = "none"
            self.final_survival_prob = 1.0


class ResNetBlock(nn.Module):
    """Basic residual block with optional per-sample stochastic depth."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        survival_prob: float,
        block_index: int = -1,
        stage_index: int = -1,
        block_in_stage: int = -1,
        stochastic_depth_mode: str = "per_sample",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.survival_prob = float(survival_prob)
        self.block_index = int(block_index)
        self.stage_index = int(stage_index)
        self.block_in_stage = int(block_in_stage)
        self.stochastic_depth_mode = stochastic_depth_mode

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            padding_mode="zeros",
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            padding_mode="zeros",
        )

        self.projection = stride != 1 or in_channels != out_channels
        if self.projection:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride, bias=False, padding_mode="zeros"
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preact = self.relu1(self.bn1(x))
        shortcut = self.shortcut(preact) if self.projection else x

        out = self.conv1(preact)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)

        if self.training and self.survival_prob < 1.0:
            mask_shape = (x.shape[0], 1, 1, 1)
            mask = torch.empty(
                mask_shape,
                device=out.device,
                dtype=out.dtype,
            ).bernoulli_(self.survival_prob)
            out = (out / self.survival_prob) * mask

        return shortcut + out


class ResNetBlockBatchDrop(nn.Module):
    """Basic residual block with per-batch stochastic depth."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        survival_prob: float,
        block_index: int = -1,
        stage_index: int = -1,
        block_in_stage: int = -1,
        stochastic_depth_mode: str = "per_batch",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.survival_prob = float(survival_prob)
        self.block_index = int(block_index)
        self.stage_index = int(stage_index)
        self.block_in_stage = int(block_in_stage)
        self.stochastic_depth_mode = stochastic_depth_mode

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            padding_mode="zeros",
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            padding_mode="zeros",
        )

        self.projection = stride != 1 or in_channels != out_channels
        if self.projection:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride, bias=False, padding_mode="zeros"
            )
        else:
            self.shortcut = nn.Identity()

    def _residual_from_preact(self, preact: torch.Tensor) -> torch.Tensor:
        out = self.conv1(preact)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        return out

    def _residual(self, x: torch.Tensor) -> torch.Tensor:
        preact = self.relu1(self.bn1(x))
        return self._residual_from_preact(preact)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preact = self.relu1(self.bn1(x)) if self.projection else None
        shortcut = self.shortcut(preact) if preact is not None else x
        if self.training and self.survival_prob < 1.0:
            if torch.rand(()).item() < self.survival_prob:
                residual = self._residual_from_preact(preact) if preact is not None else self._residual(x)
                return shortcut + residual / self.survival_prob
            return shortcut
        residual = self._residual_from_preact(preact) if preact is not None else self._residual(x)
        return shortcut + residual


class ResNetCIFAR(nn.Module):
    """Pre-activation ResNet for CIFAR-100 classification."""

    def __init__(self, config: ModelConfig, num_classes: int = 100) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.sd_on = config.sd_on
        self.stochastic_depth_mode = config.stochastic_depth_mode
        self.final_survival_prob = config.final_survival_prob

        blocks_per_stage = (config.depth - 2) // 6
        total_blocks = 3 * blocks_per_stage
        block_idx = 0

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False, padding_mode="zeros")
        filters_list = [16, 32, 64]
        layers: list[nn.Module] = []
        in_channels = 16

        for stage_index, out_channels in enumerate(filters_list):
            for block_in_stage in range(blocks_per_stage):
                stride = 1 if block_in_stage == 0 and stage_index == 0 else 2 if block_in_stage == 0 else 1
                if config.sd_on:
                    survival_prob = 1.0 - ((block_idx + 1) / total_blocks) * (1.0 - config.final_survival_prob)
                else:
                    survival_prob = 1.0

                block_cls = ResNetBlockBatchDrop if config.stochastic_depth_mode == "per_batch" else ResNetBlock
                layers.append(
                    block_cls(
                        in_channels,
                        out_channels,
                        stride,
                        survival_prob,
                        block_index=block_idx,
                        stage_index=stage_index,
                        block_in_stage=block_in_stage,
                        stochastic_depth_mode=config.stochastic_depth_mode,
                    )
                )
                in_channels = out_channels
                block_idx += 1

        self.layers = nn.Sequential(*layers)
        self.bn_final = nn.BatchNorm2d(out_channels)
        self.relu_final = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(out_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.layers(x)
        x = self.bn_final(x)
        x = self.relu_final(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.classifier(x)
