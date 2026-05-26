"""Shared utilities for bottleneck ResNet stochastic-depth experiments."""

import os
import random
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim


LR_DECAY_FACTOR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4


def set_seed(seed: int = 42) -> None:
    """Set pseudo-random seeds for reproducible experiment initialization.

    cuDNN benchmarking remains enabled because the project reports practical
    training time.  Exact bitwise determinism is therefore not guaranteed, but
    initialization and stochastic-depth sampling are seeded.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def create_optimizer(model_parameters, lr: float = 0.1):
    """Create the SGD optimizer used for bottleneck ResNet training."""
    return optim.SGD(model_parameters, lr=lr, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)


def adjust_learning_rate(optimizer, epoch: int, num_epochs: int, lr: float = 0.1) -> float:
    """Decay the learning rate at 50% and 75% of the training schedule."""
    decay_epoch1 = int(num_epochs * 0.5)
    decay_epoch2 = int(num_epochs * 0.75)

    if epoch >= decay_epoch2:
        lr *= LR_DECAY_FACTOR**2
    elif epoch >= decay_epoch1:
        lr *= LR_DECAY_FACTOR

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def plot_histories(log_dfs, labels, times, avg_batch_times, output_dir: str) -> str:
    """Plot loss, accuracy, and timing for all bottleneck ResNet variants."""
    os.makedirs(output_dir, exist_ok=True)
    colors = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    label_to_color = {label: next(colors) for label in labels}

    plt.figure(figsize=(18, 5.5))

    plt.subplot(1, 3, 1)
    for log_df, label in zip(log_dfs, labels):
        color = label_to_color[label]
        x_axis = log_df["epoch"] if "epoch" in log_df else range(1, len(log_df) + 1)
        plt.plot(x_axis, log_df["loss"], color=color, label=f"{label} train")
        plt.plot(x_axis, log_df["val_loss"], "--", color=color, label=f"{label} validation")
    plt.title("Cross-Entropy Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)

    plt.subplot(1, 3, 2)
    for log_df, label in zip(log_dfs, labels):
        color = label_to_color[label]
        x_axis = log_df["epoch"] if "epoch" in log_df else range(1, len(log_df) + 1)
        plt.plot(x_axis, log_df["accuracy"] * 100.0, color=color, label=f"{label} train")
        plt.plot(x_axis, log_df["val_accuracy"] * 100.0, "--", color=color, label=f"{label} validation")
    plt.title("Classification Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)

    plt.subplot(1, 3, 3)
    bar_colors = [label_to_color[label] for label in labels]
    bars = plt.bar(labels, times, color=bar_colors)
    plt.title("Total Training Time")
    plt.ylabel("Time (seconds)")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)

    y_offset = max(times) * 0.01 if times else 0.0
    for bar, total_time, avg_batch_time in zip(bars, times, avg_batch_times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_offset,
            f"{total_time:.1f}s\n{avg_batch_time:.4f}s/batch",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    png_path = os.path.join(output_dir, "training_comparison.png")
    pdf_path = os.path.join(output_dir, "training_comparison.pdf")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {png_path}")
    print(f"Vector plot saved: {pdf_path}")
    return png_path
