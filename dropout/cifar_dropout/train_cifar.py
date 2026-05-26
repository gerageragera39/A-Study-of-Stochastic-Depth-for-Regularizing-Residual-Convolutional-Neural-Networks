"""Training utilities for CIFAR-100 ResNet experiments.

The training loop is shared by the baseline, per-batch stochastic-depth, and
per-sample stochastic-depth conditions.  Keeping one loop for all conditions
ensures that differences in measured wall-clock time are attributable to the
model forward pass rather than to different optimization code.
"""

import os
import time

import pandas as pd
import torch
import torch.nn as nn

from data_loader import load_cifar100_dataset, make_dataloaders
from resnet_cifar_model import ResNetCIFAR
from utils import adjust_learning_rate, create_cifar_optimizer, set_seed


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


def _autocast_enabled(device: torch.device) -> bool:
    """Enable mixed precision only when CUDA is available."""
    return device.type == "cuda"


def _experiment_name(config) -> str:
    """Return a human-readable name for console output and metadata."""
    if not config.sd_on or config.stochastic_depth_mode == "none":
        return "baseline without stochastic depth"
    return f"stochastic depth ({config.stochastic_depth_mode.replace('_', ' ')})"


def train_single_model_cifar100(config, data_dir: str = "./data"):
    """Train one CIFAR-100 model and persist its metrics and checkpoint.

    Args:
        config: ``ModelConfig`` instance defining the architecture and stochastic
            depth condition.
        data_dir: Directory containing the CIFAR-100 files expected by
            ``torchvision.datasets.CIFAR100``.

    Returns:
        A tuple ``(history, total_training_time, average_batch_time)`` where
        ``history`` is a pandas DataFrame with one row per epoch.
    """
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = _autocast_enabled(device)
    print(f"Using device: {device}")

    trainset, testset = load_cifar100_dataset(data_dir=data_dir)
    trainloader, testloader = make_dataloaders(trainset, testset, config.batch_size)
    print("\nCIFAR-100 classes: 100")
    print(f"Training samples: {len(trainset)}; test samples: {len(testset)}")

    model = ResNetCIFAR(config, num_classes=100).to(device)
    model = torch.compile(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = create_cifar_optimizer(model.parameters())
    criterion = nn.CrossEntropyLoss()

    out_dir = os.path.join(config.output_dir, f"seed_{config.seed}")
    os.makedirs(out_dir, exist_ok=True)
    csv_file = os.path.join(out_dir, "timing_history.csv")

    print(f"Starting CIFAR-100 training: {_experiment_name(config)}")
    start_train_time = time.time()
    epoch_times: list[float] = []
    history_rows: list[dict[str, float]] = []
    scaler = torch.amp.GradScaler(enabled=use_amp)

    for epoch in range(config.epochs):
        current_lr = adjust_learning_rate(optimizer, epoch)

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

    model.eval()
    final_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
        for data, target in testloader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            output = model(data)
            final_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

    final_loss /= len(testloader)
    final_acc = 100.0 * correct / total
    average_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    num_batches = len(trainloader) * config.epochs
    avg_batch_time = total_train_time / num_batches if num_batches > 0 else 0.0

    log_df.to_csv(csv_file, index=False)
    model_path = os.path.join(out_dir, "model.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": config.epochs,
            "loss": final_loss,
            "config": config,
        },
        model_path,
    )

    print(f"Final test accuracy: {final_acc:.4f}%; loss: {final_loss:.4f}")
    print(f"Total training time: {total_train_time:.2f} seconds")
    print(f"Average epoch time: {average_epoch_time:.4f} seconds")
    print(f"Average batch time: {avg_batch_time:.4f} seconds")
    print(f"History saved: {csv_file}")
    print(f"Model saved: {model_path}")

    return log_df, total_train_time, avg_batch_time
