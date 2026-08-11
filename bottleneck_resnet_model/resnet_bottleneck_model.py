"""Bottleneck ResNet models for stochastic-depth comparison experiments.

The module implements ImageNet-style ResNet-50 and ResNet-101 classifiers with
pre-activation bottleneck blocks.  Each residual block can operate in one of
three experimental conditions:

* ``none``: deterministic baseline without stochastic depth.
* ``per_batch``: one Bernoulli decision is used for the whole mini-batch; dropped
  blocks return only the shortcut and avoid residual-branch computation.
* ``per_sample``: independent Bernoulli decisions are sampled per image; the
  residual branch is fully computed and then masked sample-wise.

The stochastic-depth algorithms are intentionally implemented explicitly in the
block forward pass so that the computational difference between per-batch and
per-sample stochastic depth remains visible and auditable.  Survival probabilities
use ``survival_prob_l = 1 - (l / L) * (1 - pL)``, with one-based ``l`` from 1 to
``L``; for zero-based Python indices, ``l = current_block + 1``.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn


StochasticDepthMode = Literal["none", "per_batch", "per_sample"]


@dataclass
class BottleneckModelConfig:
    """Configuration for a bottleneck ResNet experiment.

    Attributes:
        seed: Random seed used before model initialization and training.
        depth: Bottleneck ResNet depth; supported values are 50 and 101.
        sd_on: Backward-compatible switch enabling stochastic depth.
        final_survival_prob: Survival probability assigned to the final residual
            block when stochastic depth is enabled.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        output_dir: Directory for checkpoints and metric histories.
        stochastic_depth_mode: Experimental condition: ``none``, ``per_batch``,
            or ``per_sample``.
        test_split: Retained for compatibility with previous experiment metadata.
    """

    seed: int
    depth: int
    sd_on: bool
    final_survival_prob: float
    epochs: int
    batch_size: int
    output_dir: str
    stochastic_depth_mode: StochasticDepthMode = "per_batch"
    test_split: float = 0.1

    def __post_init__(self) -> None:
        valid_bottleneck_depths = {50, 101}
        if self.depth not in valid_bottleneck_depths:
            raise ValueError(f"Depth must be one of {sorted(valid_bottleneck_depths)} for the bottleneck architecture.")
        if self.stochastic_depth_mode not in {"none", "per_batch", "per_sample"}:
            raise ValueError("stochastic_depth_mode must be one of: none, per_batch, per_sample.")
        if not 0.0 < self.final_survival_prob <= 1.0:
            raise ValueError("final_survival_prob must be in the interval (0, 1].")
        if not self.sd_on:
            self.stochastic_depth_mode = "none"
            self.final_survival_prob = 1.0


class BottleneckBlock(nn.Module):
    """Pre-activation bottleneck block with selectable stochastic-depth mode."""

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        survival_prob: float = 1.0,
        downsample: nn.Module | None = None,
        stochastic_depth_mode: StochasticDepthMode = "none",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.survival_prob = survival_prob
        self.expanded_channels = out_channels * self.expansion
        self.downsample = downsample
        self.stochastic_depth_mode = stochastic_depth_mode

        # The first 1 x 1 convolution reduces the channel dimensionality.
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # The 3 x 3 convolution performs spatial processing and optional
        # downsampling at the first block of a stage.
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        # The final 1 x 1 convolution expands the representation back to the
        # bottleneck block's output dimensionality.
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu3 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_channels, self.expanded_channels, kernel_size=1, bias=False)

    def _residual_from_preact(self, preact: torch.Tensor) -> torch.Tensor:
        """Evaluate the bottleneck residual convolutions from pre-activation."""
        out = self.conv1(preact)

        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)

        out = self.bn3(out)
        out = self.relu3(out)
        out = self.conv3(out)
        return out

    def _residual(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-activate the input and evaluate the bottleneck residual branch."""
        preact = self.relu1(self.bn1(x))
        return self._residual_from_preact(preact)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual block under the selected stochastic-depth mode."""
        if self.downsample is None:
            preact = None
            identity = x
        else:
            preact = self.relu1(self.bn1(x))
            identity = self.downsample(preact)

        if not self.training or self.survival_prob >= 1.0 or self.stochastic_depth_mode == "none":
            residual = self._residual_from_preact(preact) if preact is not None else self._residual(x)
            return identity + residual

        if self.stochastic_depth_mode == "per_batch":
            # A single Bernoulli trial controls the block for the full mini-batch.
            # Dropping the block returns the shortcut without evaluating residual
            # convolutions, which is the intended computational saving.
            if torch.rand(()).item() < self.survival_prob:
                residual = self._residual_from_preact(preact) if preact is not None else self._residual(x)
                return identity + residual / self.survival_prob
            return identity

        if self.stochastic_depth_mode == "per_sample":
            # The residual branch is fully evaluated.  Independent sample-wise
            # masks are then applied, preserving the expected residual magnitude.
            out = self._residual_from_preact(preact) if preact is not None else self._residual(x)
            mask_shape = (x.shape[0], 1, 1, 1)
            mask = torch.empty(
                mask_shape,
                device=out.device,
                dtype=out.dtype,
            ).bernoulli_(self.survival_prob)
            return identity + (out / self.survival_prob) * mask

        raise RuntimeError(f"Unsupported stochastic-depth mode: {self.stochastic_depth_mode}")


class ResNetBottleneck(nn.Module):
    """ImageNet-style ResNet-50 or ResNet-101 classifier with bottleneck blocks."""

    def __init__(self, config: BottleneckModelConfig, num_classes: int = 102) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.sd_on = config.sd_on
        self.stochastic_depth_mode = config.stochastic_depth_mode
        self.final_survival_prob = config.final_survival_prob

        if config.depth == 50:
            self.layers_config = [3, 4, 6, 3]
        elif config.depth == 101:
            self.layers_config = [3, 4, 23, 3]
        else:
            raise ValueError(f"Unsupported depth: {config.depth}")

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        total_blocks = sum(self.layers_config)
        block_idx = 0
        self.stage1 = self._make_stage(64, 64, self.layers_config[0], stride=1, block_idx=block_idx, total_blocks=total_blocks)
        block_idx += self.layers_config[0]
        self.stage2 = self._make_stage(256, 128, self.layers_config[1], stride=2, block_idx=block_idx, total_blocks=total_blocks)
        block_idx += self.layers_config[1]
        self.stage3 = self._make_stage(512, 256, self.layers_config[2], stride=2, block_idx=block_idx, total_blocks=total_blocks)
        block_idx += self.layers_config[2]
        self.stage4 = self._make_stage(1024, 512, self.layers_config[3], stride=2, block_idx=block_idx, total_blocks=total_blocks)

        self.bn_final = nn.BatchNorm2d(2048)
        self.relu_final = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(2048, num_classes)

    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
        block_idx: int,
        total_blocks: int,
    ) -> nn.Sequential:
        """Construct one residual stage and assign linear survival probabilities."""
        layers: list[nn.Module] = []
        downsample = None

        if stride != 1 or in_channels != out_channels * BottleneckBlock.expansion:
            downsample = nn.Conv2d(
                in_channels, out_channels * BottleneckBlock.expansion, kernel_size=1, stride=stride, bias=False
            )

        for i in range(num_blocks):
            if self.sd_on:
                current_block = block_idx + i
                survival_prob = 1.0 - ((current_block + 1) / total_blocks) * (1.0 - self.final_survival_prob)
            else:
                survival_prob = 1.0

            block_downsample = downsample if i == 0 else None
            block_stride = stride if i == 0 else 1
            layers.append(
                BottleneckBlock(
                    in_channels,
                    out_channels,
                    block_stride,
                    survival_prob,
                    block_downsample,
                    self.stochastic_depth_mode,
                )
            )
            in_channels = out_channels * BottleneckBlock.expansion

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for a mini-batch of images."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = self.bn_final(x)
        x = self.relu_final(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
