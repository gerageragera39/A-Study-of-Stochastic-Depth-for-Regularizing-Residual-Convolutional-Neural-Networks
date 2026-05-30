"""Shared utilities for CIFAR-100 stochastic-depth experiments."""

import os
import random
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim


INITIAL_LEARNING_RATE = 0.1
LR_DECAY_FACTOR = 0.1
LR_DECAY_EPOCHS = [150, 225]
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4


def set_seed(seed: int = 42) -> None:
    """Set pseudo-random seeds for reproducible experiment initialization.

    cuDNN benchmarking remains enabled because this project compares practical
    training time.  Consequently, exact bitwise determinism is not guaranteed,
    but model initialization, data-order seeds, and stochastic-depth draws are
    controlled by the provided seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def create_cifar_optimizer(model_parameters):
    """Create the SGD optimizer used in the CIFAR-100 experiments."""
    return optim.SGD(
        model_parameters,
        lr=INITIAL_LEARNING_RATE,
        momentum=MOMENTUM,
        nesterov=True,
        weight_decay=WEIGHT_DECAY,
    )


def adjust_learning_rate(optimizer, epoch: int) -> float:
    """Apply the fixed CIFAR learning-rate schedule."""
    lr = INITIAL_LEARNING_RATE
    if epoch >= LR_DECAY_EPOCHS[1]:
        lr *= LR_DECAY_FACTOR**2
    elif epoch >= LR_DECAY_EPOCHS[0]:
        lr *= LR_DECAY_FACTOR

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def plot_histories_cifar100(log_dfs, labels, times, avg_batch_times, output_dir: str) -> str:
    """Plot loss, accuracy, and timing for all CIFAR-100 variants.

    Args:
        log_dfs: One history DataFrame per experimental condition.
        labels: Labels corresponding to ``log_dfs``.
        times: Total training time for each condition.
        avg_batch_times: Average batch time for each condition.  These values
            are included in the timing panel annotations.
        output_dir: Directory in which figures are saved.

    Returns:
        Path to the PNG figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    colors = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    label_to_color = {label: next(colors) for label in labels}

    plt.figure(figsize=(18, 5.5))

    plt.subplot(1, 3, 1)
    for log_df, label in zip(log_dfs, labels):
        color = label_to_color[label]
        x_axis = log_df["epoch"] if "epoch" in log_df else range(1, len(log_df) + 1)
        train_loss_col = "train_loss" if "train_loss" in log_df else "loss"
        plt.plot(x_axis, log_df[train_loss_col], color=color, label=f"{label} train")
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
        train_acc_col = "train_accuracy" if "train_accuracy" in log_df else "accuracy"
        plt.plot(x_axis, log_df[train_acc_col] * 100.0, color=color, label=f"{label} train")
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
    png_path = os.path.join(output_dir, "cifar100_training_comparison.png")
    pdf_path = os.path.join(output_dir, "cifar100_training_comparison.pdf")
    plt.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {png_path}")
    print(f"Vector plot saved: {pdf_path}")
    return png_path
