"""ResNet models for CIFAR-100 stochastic-depth experiments.

This module contains a compact pre-activation ResNet implementation for
CIFAR-sized images.  The code intentionally exposes three experimental
conditions while keeping the residual-block computations themselves unchanged:

1. ``none``: the residual branch is always evaluated and added to the shortcut.
2. ``per_batch``: one Bernoulli decision is sampled for the whole mini-batch; if
   the block is dropped, the residual branch is not evaluated.  This is the
   computationally efficient stochastic-depth variant.
3. ``per_sample``: one Bernoulli decision is sampled for each image in the
   mini-batch; the residual branch is evaluated for all samples and then masked.
   This variant matches sample-wise stochastic depth but does not skip residual
   computations.

The survival probabilities follow the linear schedule from the stochastic-depth
literature: ``survival_prob_l = 1 - (l / L) * (1 - pL)``.  Here ``l`` is
one-based from 1 to ``L``; for zero-based Python indices, ``l = block_idx + 1``.
The conceptual input ``H_0`` has probability 1.0, while the first residual block
has probability ``1 - (1 / L) * (1 - pL)``.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


StochasticDepthMode = Literal["none", "per_batch", "per_sample"]


@dataclass
class ModelConfig:
    """Configuration for a CIFAR pre-activation ResNet experiment.

    Attributes:
        seed: Random seed used before model construction and training.
        depth: ResNet depth.  For the CIFAR architecture, ``(depth - 2)`` must be
            divisible by 6; common choices are 20, 32, 44, 56, and 110.
        sd_on: Backward-compatible switch enabling stochastic depth.  The main
            scripts set this consistently with ``stochastic_depth_mode``.
        final_survival_prob: Survival probability assigned to the final residual
            block when stochastic depth is enabled.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        output_dir: Directory in which metrics and checkpoints are written.
        stochastic_depth_mode: Experimental stochastic-depth condition.  Use
            ``none`` for the baseline, ``per_batch`` for computational skipping,
            and ``per_sample`` for sample-wise masking after full computation.
        test_split: Retained for compatibility with earlier experiment metadata.
    """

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
    """Basic residual block with per-sample stochastic depth.

    The residual branch is always evaluated.  During training, if the survival
    probability is below one, a Bernoulli mask with shape ``(batch, 1, 1, 1)`` is
    sampled and applied after scaling by ``1 / survival_prob``.  This preserves
    the expected residual contribution while allowing different samples in the
    same mini-batch to drop the block independently.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int, survival_prob: float) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.survival_prob = survival_prob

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

        # The shortcut performs projection only when spatial resolution or the
        # number of channels changes.  Otherwise, it is an identity mapping.
        self.projection = stride != 1 or in_channels != out_channels
        if self.projection:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride, bias=False, padding_mode="zeros"
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``shortcut(x) + residual(x)`` with optional per-sample masking."""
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
    """Basic residual block with per-batch stochastic depth.

    A single Bernoulli variable determines whether the residual branch is kept
    for the entire mini-batch.  If the block is dropped, only the shortcut path is
    returned and the residual branch is not evaluated.  This is the variant used
    to measure the possible wall-clock benefit of stochastic depth.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int, survival_prob: float) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.survival_prob = survival_prob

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
        """Evaluate the residual convolutions from a pre-activated input."""
        out = self.conv1(preact)

        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        return out

    def _residual(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-activate the input and evaluate the residual branch exactly once."""
        preact = self.relu1(self.bn1(x))
        return self._residual_from_preact(preact)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the shortcut only when the whole mini-batch drops the block."""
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

        for stage, out_channels in enumerate(filters_list):
            for block_in_stage in range(blocks_per_stage):
                stride = 1 if block_in_stage == 0 and stage == 0 else 2 if block_in_stage == 0 else 1

                if config.sd_on:
                    survival_prob = 1.0 - ((block_idx + 1) / total_blocks) * (1.0 - config.final_survival_prob)
                    block_idx += 1
                else:
                    survival_prob = 1.0

                block_cls = ResNetBlockBatchDrop if config.stochastic_depth_mode == "per_batch" else ResNetBlock
                layers.append(block_cls(in_channels, out_channels, stride, survival_prob))
                in_channels = out_channels

        self.layers = nn.Sequential(*layers)
        self.bn_final = nn.BatchNorm2d(out_channels)
        self.relu_final = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(out_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for a mini-batch of CIFAR images."""
        x = self.conv1(x)
        x = self.layers(x)
        x = self.bn_final(x)
        x = self.relu_final(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.classifier(x)
