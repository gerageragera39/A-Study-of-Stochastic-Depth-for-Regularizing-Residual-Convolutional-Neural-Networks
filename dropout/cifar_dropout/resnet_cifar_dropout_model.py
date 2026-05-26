"""CIFAR-100 pre-activation ResNet with residual dropout.

This module mirrors the CIFAR stochastic-depth ResNet architecture but replaces
stochastic depth with residual dropout.  Every residual branch is always
evaluated, then one ``nn.Dropout`` layer is applied to the branch output
immediately before adding the shortcut.  There is no stochastic branching or
residual-computation skipping; dropout alone provides the regularization.

Drop rates follow the same global linear block schedule as the stochastic-depth
survival probabilities, mirrored around ``pL``::

    drop_rate_l = (1.0 - pL) * (l / (L - 1))

where ``l`` is the global zero-based residual-block index and ``L`` is the total
number of residual blocks in the network.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DropoutModelConfig:
    """Configuration for a CIFAR residual-dropout ResNet experiment."""

    seed: int
    depth: int
    pL: float
    epochs: int
    batch_size: int
    output_dir: str
    test_split: float = 0.1

    def __post_init__(self) -> None:
        if (self.depth - 2) % 6 != 0:
            raise ValueError("Depth must satisfy (depth - 2) % 6 == 0.")
        if not 0.0 < self.pL <= 1.0:
            raise ValueError("pL must be in (0, 1].")


class ResNetBlockDropout(nn.Module):
    """Basic pre-activation residual block with dropout on the residual branch."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.drop_rate = drop_rate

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
        self.dropout = nn.Dropout(p=drop_rate)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False, padding_mode="zeros"),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``shortcut(x) + dropout(residual(x))``."""
        identity = self.shortcut(x)

        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        out = self.dropout(out)

        return identity + out


class ResNetCIFARDropout(nn.Module):
    """Pre-activation ResNet for CIFAR-100 classification with residual dropout."""

    def __init__(self, config: DropoutModelConfig, num_classes: int = 100) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pL = config.pL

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
                drop_rate = (1.0 - config.pL) * (block_idx / (total_blocks - 1))
                block_idx += 1

                layers.append(ResNetBlockDropout(in_channels, out_channels, stride, drop_rate))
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


# Compatibility alias for the verbatim copied training loop, which imports
# ``ResNetCIFAR`` from a module named ``resnet_cifar_model``.
ResNetCIFAR = ResNetCIFARDropout
