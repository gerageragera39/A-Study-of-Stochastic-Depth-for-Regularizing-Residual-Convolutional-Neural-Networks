"""Bottleneck ResNet models with residual dropout.

This module mirrors the bottleneck stochastic-depth ResNet architecture but
replaces stochastic depth with residual dropout.  Every residual branch is
always evaluated, then one ``nn.Dropout`` layer is applied to the branch output
immediately before the shortcut addition.  There is no stochastic branching or
residual-computation skipping; dropout handles regularization.

Drop rates use the schedule complementary to stochastic-depth survival::

    survival_prob_l = 1 - (l / L) * (1 - pL)
    drop_rate_l = (l / L) * (1 - pL)

Here ``l`` is one-based from 1 to ``L``.  For the zero-based Python block index,
``l = current_block + 1``.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BottleneckDropoutModelConfig:
    """Configuration for a bottleneck ResNet residual-dropout experiment."""

    seed: int
    depth: int
    pL: float
    epochs: int
    batch_size: int
    output_dir: str
    test_split: float = 0.1

    def __post_init__(self) -> None:
        if self.depth not in {50, 101}:
            raise ValueError("Depth must be 50 or 101.")
        if not 0.0 < self.pL <= 1.0:
            raise ValueError("pL must be in (0, 1].")


class BottleneckBlockDropout(nn.Module):
    """Pre-activation bottleneck block with dropout on the residual branch."""

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        drop_rate: float = 0.0,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.drop_rate = drop_rate
        self.expanded_channels = out_channels * self.expansion
        self.downsample = downsample

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu3 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_channels, self.expanded_channels, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(p=drop_rate)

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
        """Return ``shortcut(x) + dropout(residual(x))``."""
        preact = self.relu1(self.bn1(x))
        identity = x if self.downsample is None else self.downsample(preact)
        out = self._residual_from_preact(preact)
        out = self.dropout(out)
        return identity + out


class ResNetBottleneckDropout(nn.Module):
    """ImageNet-style ResNet-50 or ResNet-101 classifier with residual dropout."""

    def __init__(self, config: BottleneckDropoutModelConfig, num_classes: int = 102) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pL = config.pL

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
        """Construct one residual stage and assign linear dropout rates."""
        layers: list[nn.Module] = []
        downsample = None

        if stride != 1 or in_channels != out_channels * BottleneckBlockDropout.expansion:
            downsample = nn.Conv2d(
                in_channels, out_channels * BottleneckBlockDropout.expansion, kernel_size=1, stride=stride, bias=False
            )

        for i in range(num_blocks):
            current_block = block_idx + i
            drop_rate = ((current_block + 1) / total_blocks) * (1.0 - self.pL)
            block_downsample = downsample if i == 0 else None
            block_stride = stride if i == 0 else 1
            layers.append(BottleneckBlockDropout(in_channels, out_channels, block_stride, drop_rate, block_downsample))
            in_channels = out_channels * BottleneckBlockDropout.expansion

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


# Compatibility aliases for the verbatim copied training loop, which imports
# these names from a module named ``resnet_bottleneck_model``.
BottleneckModelConfig = BottleneckDropoutModelConfig
ResNetBottleneck = ResNetBottleneckDropout
