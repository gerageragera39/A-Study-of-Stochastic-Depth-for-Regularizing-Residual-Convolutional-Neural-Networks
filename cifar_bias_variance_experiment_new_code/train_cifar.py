"""Training utilities for CIFAR-100 bias-variance stochastic-depth experiments."""

from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    from .analysis import compute_ece
    from .data_loader import load_cifar100_split_datasets, make_split_dataloaders, load_cifar100_dataset, make_dataloaders
    from .gradient_logging import (
        BackwardSignalMonitor,
        iter_residual_blocks,
        parameter_grad_norms_by_block,
        summarize_gradient_profile,
        update_to_weight_ratio_by_block,
    )
    from .resnet_cifar_model import ResNetCIFAR
    from .utils import adjust_learning_rate, create_cifar_optimizer, set_seed
except ImportError:  # pragma: no cover - direct script fallback
    from analysis import compute_ece
    from data_loader import load_cifar100_split_datasets, make_split_dataloaders, load_cifar100_dataset, make_dataloaders
    from gradient_logging import (
        BackwardSignalMonitor,
        iter_residual_blocks,
        parameter_grad_norms_by_block,
        summarize_gradient_profile,
        update_to_weight_ratio_by_block,
    )
    from resnet_cifar_model import ResNetCIFAR
    from utils import adjust_learning_rate, create_cifar_optimizer, set_seed

try:
    from cifar_model.model_factory import build_cifar_model
except Exception:  # pragma: no cover - main accuracy pipeline may be unavailable for legacy standalone use
    build_cifar_model = None


torch.set_float32_matmul_precision("high")


HISTORY_COLUMNS = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_brier",
    "val_nll",
    "val_confidence",
    "val_entropy",
    "val_ece",
    "lr",
    "epoch_time",
    "total_elapsed",
]


@dataclass(frozen=True)
class TrainOutputs:
    history: pd.DataFrame
    total_training_time: float
    average_batch_time: float
    model_path: str


def _autocast_enabled(device: torch.device) -> bool:
    return device.type == "cuda"


def _experiment_name(config) -> str:
    if not config.sd_on or config.stochastic_depth_mode == "none":
        return "baseline without stochastic depth"
    return f"stochastic depth ({config.stochastic_depth_mode.replace('_', ' ')})"


def _probability_metrics(probs: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    probs = probs.astype(np.float32, copy=False)
    targets = targets.astype(np.int64, copy=False)
    one_hot = np.zeros_like(probs, dtype=np.float32)
    one_hot[np.arange(targets.shape[0]), targets] = 1.0
    nll = -np.log(np.clip(probs[np.arange(targets.shape[0]), targets], 1e-12, 1.0)).mean()
    entropy = (-probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1).mean()
    return {
        "val_brier": float(np.sum((probs - one_hot) ** 2, axis=1).mean()),
        "val_nll": float(nll),
        "val_confidence": float(probs.max(axis=1).mean()),
        "val_entropy": float(entropy),
        "val_ece": compute_ece(probs, targets),
    }


def collect_validation_probabilities(model, loader, criterion, device: torch.device, precision: str = "fp32"):
    """Evaluate the validation/test loader and return metrics, probabilities, and targets."""
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    probs_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    autocast_enabled = device.type == "cuda" and precision != "fp32"
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
        for data, target in loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            output = model(data)
            loss = criterion(output, target)
            probs = torch.softmax(output.float(), dim=1)
            total_loss += float(loss.item()) * target.size(0)
            pred = probs.argmax(dim=1)
            correct += int(pred.eq(target).sum().item())
            total += int(target.size(0))
            probs_batches.append(probs.cpu().numpy())
            target_batches.append(target.cpu().numpy())
    probs_np = np.concatenate(probs_batches, axis=0).astype(np.float32, copy=False)
    targets_np = np.concatenate(target_batches, axis=0).astype(np.int64, copy=False)
    metrics = {
        "val_loss": float(total_loss / max(total, 1)),
        "val_accuracy": float(correct / max(total, 1)),
        **_probability_metrics(probs_np, targets_np),
    }
    return metrics, probs_np, targets_np


def _save_probabilities(
    probs: np.ndarray,
    targets: np.ndarray,
    path: str,
    epoch: int,
    seed: int,
    condition: str,
    class_count: int = 100,
    prob_dtype: str = "float16",
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dtype = np.float16 if prob_dtype == "float16" else np.float32
    np.savez_compressed(
        path,
        probs=probs.astype(dtype, copy=False),
        targets=targets.astype(np.int64, copy=False),
        epoch=np.asarray(epoch, dtype=np.int64),
        seed=np.asarray(seed, dtype=np.int64),
        condition=np.asarray(condition),
        class_count=np.asarray(class_count, dtype=np.int64),
    )


def _append_csv(path: str, rows: list[dict], columns: list[str]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(rows)
    if columns:
        for column in columns:
            if column not in df.columns:
                df[column] = np.nan
        df = df[columns]
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def _make_gradient_rows(model, monitor, condition: str, seed: int, epoch: int, batch_idx: int, optimizer, current_lr: float):
    param_norms = parameter_grad_norms_by_block(model)
    update_ratios = update_to_weight_ratio_by_block(model, optimizer=optimizer, current_lr=current_lr)
    activation_records = monitor.pop_records() if monitor is not None else {}
    rows = []
    for block_index, block in iter_residual_blocks(model):
        activation = activation_records.get(block_index, {})
        rows.append(
            {
                "condition": condition,
                "seed": seed,
                "epoch": epoch,
                "batch_idx": batch_idx,
                "block_index": block_index,
                "stage_index": int(getattr(block, "stage_index", -1)),
                "survival_prob": float(getattr(block, "survival_prob", 1.0)),
                "param_grad_norm": param_norms.get(block_index, np.nan),
                "grad_input_norm": activation.get("grad_input_norm", np.nan),
                "grad_output_norm": activation.get("grad_output_norm", np.nan),
                "update_to_weight_ratio": update_ratios.get(block_index, np.nan),
            }
        )
    summary = {
        "condition": condition,
        "seed": seed,
        "epoch": epoch,
        "batch_idx": batch_idx,
        **summarize_gradient_profile(rows),
    }
    return rows, summary


def train_single_model_cifar100(
    config,
    data_dir: str = "data/processed/cifar100",
    condition: str | None = None,
    condition_label: str | None = None,
    root_output_dir: str | None = None,
    eval_every: int = 1,
    save_probs_every: int | None = None,
    gradient_log_every: int = 50,
    compile_model: bool = False,
    skip_gradient_logging: bool = False,
    prob_dtype: str = "float16",
    split_dir: str = "data/splits/cifar100",
    use_prepared_split: bool = True,
    num_workers: int | None = None,
    precision: str = "fp32",
):
    """Train one model, save per-run history, probabilities, gradient logs, and checkpoint."""
    set_seed(config.seed)
    condition = condition or config.stochastic_depth_mode
    condition_label = condition_label or condition
    root_output_dir = root_output_dir or config.output_dir
    eval_every = max(1, int(eval_every))
    save_probs_every = None if save_probs_every in (None, 0) else max(1, int(save_probs_every))
    gradient_log_every = max(1, int(gradient_log_every))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_enabled = device.type == "cuda" and precision != "fp32"
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    print(f"Using device: {device}")

    if use_prepared_split:
        trainset, valset, official_testset = load_cifar100_split_datasets(data_dir=data_dir, split_dir=split_dir)
        loader_generator = torch.Generator()
        loader_generator.manual_seed(int(config.seed))
        trainloader, valloader, _testloader = make_split_dataloaders(
            trainset, valset, official_testset, config.batch_size, num_workers=num_workers, generator=loader_generator
        )
        print("\nCIFAR-100 classes: 100")
        print(f"Training samples: {len(trainset)}; validation samples: {len(valset)}; official test samples: {len(official_testset)}")
    else:
        trainset, testset = load_cifar100_dataset(data_dir=data_dir)
        trainloader, valloader = make_dataloaders(trainset, testset, config.batch_size, num_workers=num_workers)
        print("WARNING: using legacy official test evaluation split; this is not valid for new thesis results.")

    if condition == "dropout":
        if build_cifar_model is None:
            raise RuntimeError("dropout condition requires the main cifar_model.model_factory module.")
        model = build_cifar_model(condition="dropout", seed=int(config.seed), depth=int(config.depth), pL=float(config.final_survival_prob), num_classes=100).to(device)
    else:
        model = ResNetCIFAR(config, num_classes=100).to(device)
    gradient_enabled = not skip_gradient_logging
    if compile_model and gradient_enabled:
        print("WARNING: Disabling torch.compile because gradient monitoring is enabled. Use --compile-with-gradient-logging to override.")
        compile_model = False
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    optimizer = create_cifar_optimizer(model.parameters())
    criterion = nn.CrossEntropyLoss()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))
    except TypeError:  # pragma: no cover - older PyTorch compatibility
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and precision == "fp16"))

    history_dir = os.path.join(root_output_dir, "outputs", "histories", condition, f"seed_{config.seed}")
    prediction_dir = os.path.join(root_output_dir, "outputs", "predictions", condition, f"seed_{config.seed}")
    run_dir = os.path.join(root_output_dir, "outputs", "checkpoints", condition, f"seed_{config.seed}")
    gradient_dir = os.path.join(root_output_dir, "gradient_logs", condition, f"seed_{config.seed}")
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(prediction_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)
    if gradient_enabled:
        os.makedirs(gradient_dir, exist_ok=True)
    history_path = os.path.join(history_dir, "history.csv")
    gradient_block_path = os.path.join(gradient_dir, "gradient_by_block.csv")
    gradient_summary_path = os.path.join(gradient_dir, "gradient_summary.csv")
    for path in [history_path, gradient_block_path, gradient_summary_path]:
        if os.path.exists(path):
            os.remove(path)

    print(f"Starting CIFAR-100 training: {condition_label} ({_experiment_name(config)})")
    start_train_time = time.time()
    epoch_times: list[float] = []
    history_rows: list[dict[str, float | int]] = []
    logged_batches = 0
    best_val_accuracy = -float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    monitor = BackwardSignalMonitor(model) if gradient_enabled else None
    if monitor is not None:
        monitor.register()

    try:
        for epoch in range(1, config.epochs + 1):
            current_lr = adjust_learning_rate(optimizer, epoch - 1)
            model.train()
            train_loss_sum = 0.0
            correct_train = 0
            total_train = 0
            epoch_start_time = time.time()

            for batch_idx, (data, target) in enumerate(trainloader):
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    output = model(data)
                    loss = criterion(output, target)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                should_log_grad = gradient_enabled and (logged_batches % gradient_log_every == 0)
                if should_log_grad:
                    try:
                        block_rows, summary_row = _make_gradient_rows(
                            model, monitor, condition, config.seed, epoch, batch_idx, optimizer, current_lr
                        )
                        _append_csv(
                            gradient_block_path,
                            block_rows,
                            [
                                "condition",
                                "seed",
                                "epoch",
                                "batch_idx",
                                "block_index",
                                "stage_index",
                                "survival_prob",
                                "param_grad_norm",
                                "grad_input_norm",
                                "grad_output_norm",
                                "update_to_weight_ratio",
                            ],
                        )
                        _append_csv(
                            gradient_summary_path,
                            [summary_row],
                            [
                                "condition",
                                "seed",
                                "epoch",
                                "batch_idx",
                                "mean_param_grad_norm",
                                "std_param_grad_norm",
                                "min_param_grad_norm",
                                "max_param_grad_norm",
                                "early_to_late_grad_ratio",
                                "mean_update_to_weight_ratio",
                                "grad_profile_cv",
                            ],
                        )
                    except Exception as exc:
                        print(f"WARNING: Gradient logging failed at epoch={epoch}, batch={batch_idx}; continuing. Reason: {exc}")
                logged_batches += 1

                scaler.step(optimizer)
                scaler.update()

                train_loss_sum += float(loss.item()) * target.size(0)
                pred = output.argmax(dim=1)
                correct_train += int(pred.eq(target).sum().item())
                total_train += int(target.size(0))

            train_loss = train_loss_sum / max(total_train, 1)
            train_acc = correct_train / max(total_train, 1)
            eval_due = (epoch % eval_every == 0) or (epoch == config.epochs)
            periodic_probs_due = save_probs_every is not None and (epoch % save_probs_every == 0)
            save_probs_due = periodic_probs_due or (epoch == config.epochs)

            val_metrics = {
                "val_loss": np.nan,
                "val_accuracy": np.nan,
                "val_brier": np.nan,
                "val_nll": np.nan,
                "val_confidence": np.nan,
                "val_entropy": np.nan,
                "val_ece": np.nan,
            }
            if eval_due:
                val_metrics, probs_np, targets_np = collect_validation_probabilities(model, valloader, criterion, device, precision=precision)
                improved = (
                    val_metrics["val_accuracy"] > best_val_accuracy
                    or (val_metrics["val_accuracy"] == best_val_accuracy and val_metrics["val_loss"] < best_val_loss)
                )
                if improved:
                    previous_best_epoch = best_epoch
                    if previous_best_epoch and (save_probs_every is None or previous_best_epoch % save_probs_every != 0):
                        previous_path = os.path.join(prediction_dir, f"epoch_{previous_best_epoch:03d}_probs.npz")
                        if os.path.exists(previous_path):
                            os.remove(previous_path)
                    best_val_accuracy = float(val_metrics["val_accuracy"])
                    best_val_loss = float(val_metrics["val_loss"])
                    best_epoch = int(epoch)
                    prob_path = os.path.join(prediction_dir, f"epoch_{epoch:03d}_probs.npz")
                    _save_probabilities(probs_np, targets_np, prob_path, epoch, config.seed, condition, 100, prob_dtype)
                if save_probs_due:
                    prob_path = os.path.join(prediction_dir, f"epoch_{epoch:03d}_probs.npz")
                    _save_probabilities(probs_np, targets_np, prob_path, epoch, config.seed, condition, 100, prob_dtype)
            elif save_probs_due:
                print(f"WARNING: save_probs_every requested at epoch {epoch}, but eval_every skipped validation; no probabilities saved.")

            epoch_time = time.time() - epoch_start_time
            epoch_times.append(epoch_time)
            total_elapsed = time.time() - start_train_time
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                **val_metrics,
                "lr": current_lr,
                "epoch_time": epoch_time,
                "total_elapsed": total_elapsed,
            }
            history_rows.append(row)
            pd.DataFrame(history_rows, columns=HISTORY_COLUMNS).to_csv(history_path, index=False)

            print(
                f"Epoch {epoch}/{config.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Train Acc: {100.0 * train_acc:.2f}% | "
                f"Val Acc: {100.0 * val_metrics['val_accuracy']:.2f}% | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.2f}s"
            )
    finally:
        if monitor is not None:
            monitor.close()

    total_train_time = time.time() - start_train_time
    log_df = pd.DataFrame(history_rows, columns=HISTORY_COLUMNS)
    model_path = os.path.join(run_dir, "model.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": config.epochs,
            "config": config,
            "condition": condition,
        },
        model_path,
    )
    average_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    num_batches = len(trainloader) * config.epochs
    avg_batch_time = total_train_time / num_batches if num_batches > 0 else 0.0

    print(f"Total training time: {total_train_time:.2f} seconds")
    print(f"Average epoch time: {average_epoch_time:.4f} seconds")
    print(f"Average batch time: {avg_batch_time:.4f} seconds")
    print(f"History saved: {history_path}")
    print(f"Model saved: {model_path}")
    print(f"Best validation epoch for saved probabilities: {best_epoch}")
    selection_path = os.path.join(prediction_dir, "checkpoint_selection.json")
    with open(selection_path, "w", encoding="utf-8") as stream:
        json.dump({"best_validation_epoch": int(best_epoch), "final_epoch": int(config.epochs)}, stream, indent=2)
    return log_df, total_train_time, avg_batch_time
