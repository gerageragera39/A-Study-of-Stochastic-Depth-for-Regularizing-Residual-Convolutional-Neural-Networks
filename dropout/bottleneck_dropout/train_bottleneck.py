"""Training utilities for bottleneck ResNet stochastic-depth experiments.

All experimental variants share this training loop.  The only difference between
conditions is the stochastic-depth mode stored in ``BottleneckModelConfig`` and
implemented in the model's residual blocks.
"""

import os
import time

import pandas as pd
import torch
import torch.nn as nn

from resnet_bottleneck_model import BottleneckModelConfig, ResNetBottleneck
from utils import adjust_learning_rate, create_optimizer, set_seed


torch.set_float32_matmul_precision("high")


HISTORY_COLUMNS = [
    "epoch",
    "epoch_time",
    "total_elapsed",
    "loss",
    "val_loss",
    "accuracy",
    "val_accuracy",
]


def _experiment_name(config: BottleneckModelConfig) -> str:
    """Return a human-readable name for console output and metadata."""
    if not config.sd_on or config.stochastic_depth_mode == "none":
        return "baseline without stochastic depth"
    return f"stochastic depth ({config.stochastic_depth_mode.replace('_', ' ')})"


def train_bottleneck_optimized(
    config: BottleneckModelConfig,
    trainloader,
    testloader,
    num_classes: int,
    learning_rate: float = 0.1,
):
    """Train one bottleneck ResNet and write its history and checkpoint.

    Args:
        config: Model and stochastic-depth configuration.
        trainloader: DataLoader for the training split.
        testloader: DataLoader for the validation/test split.
        num_classes: Number of classification categories.
        learning_rate: Initial SGD learning rate.

    Returns:
        ``(history, total_training_time, average_batch_time)``.
    """
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device: {device}")

    model = ResNetBottleneck(config, num_classes=num_classes).to(device)
    optimizer = create_optimizer(model.parameters(), lr=learning_rate)
    model = torch.compile(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ResNet-{config.depth} total parameters: {total_params:,}")
    print(f"ResNet-{config.depth} trainable parameters: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()
    out_dir = config.output_dir
    os.makedirs(out_dir, exist_ok=True)
    csv_file = os.path.join(out_dir, f"resnet_{config.depth}_timing_history.csv")

    print(f"Starting ResNet-{config.depth} training: {_experiment_name(config)}")
    start_train_time = time.time()
    epoch_times: list[float] = []
    history_rows: list[dict[str, float]] = []
    scaler = torch.amp.GradScaler(enabled=use_amp)

    for epoch in range(config.epochs):
        current_lr = adjust_learning_rate(optimizer, epoch, config.epochs, learning_rate)

        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        epoch_start_time = time.time()

        for data, target in trainloader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                output = model(data)
                loss = criterion(output, target)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct_train += pred.eq(target.view_as(pred)).sum().item()
            total_train += target.size(0)

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            for data, target in testloader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                output = model(data)
                val_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct_val += pred.eq(target.view_as(pred)).sum().item()
                total_val += target.size(0)

        train_loss /= len(trainloader)
        val_loss /= len(testloader)
        train_acc = 100.0 * correct_train / total_train
        val_acc = 100.0 * correct_val / total_val
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        total_elapsed = time.time() - start_train_time

        history_rows.append(
            {
                "epoch": epoch + 1,
                "epoch_time": epoch_time,
                "total_elapsed": total_elapsed,
                "loss": train_loss,
                "val_loss": val_loss,
                "accuracy": train_acc / 100.0,
                "val_accuracy": val_acc / 100.0,
            }
        )

        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )

    total_train_time = time.time() - start_train_time
    log_df = pd.DataFrame(history_rows, columns=HISTORY_COLUMNS)
    log_df.to_csv(csv_file, index=False)

    model_path = os.path.join(out_dir, f"resnet_{config.depth}_{config.stochastic_depth_mode}_epoch_{config.epochs}.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        model_path,
    )

    average_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    num_batches = len(trainloader) * config.epochs
    avg_batch_time = total_train_time / num_batches if num_batches > 0 else 0.0

    print(f"History saved: {csv_file}")
    print(f"Model saved: {model_path}")
    print(f"Total training time: {total_train_time:.2f} seconds")
    print(f"Average epoch time: {average_epoch_time:.4f} seconds")
    print(f"Average batch time: {avg_batch_time:.4f} seconds")

    return log_df, total_train_time, avg_batch_time
