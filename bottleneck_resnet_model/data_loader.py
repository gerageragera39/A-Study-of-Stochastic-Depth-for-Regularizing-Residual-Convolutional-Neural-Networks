"""Data loading utilities for processed bottleneck image datasets."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from experiment_utils import dataloader_worker_init_fn
from torchvision.datasets import ImageFolder

IMAGE_SIZE = 224
SUPPORTED_BOTTLENECK_DATASETS = ("caltech256", "google4", "oxford102", "stanford120")


def _default_num_workers() -> int:
    """Use SLURM_CPUS_PER_TASK when available, otherwise choose a safe local default."""
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus and slurm_cpus.isdigit():
        return max(0, int(slurm_cpus))
    cpu_count = os.cpu_count() or 2
    return max(0, min(8, cpu_count // 2))


def load_normalization_statistics(
    normalization_file: str | os.PathLike[str],
) -> tuple[list[float], list[float]]:
    """Load and validate RGB training-split statistics from JSON."""
    path = Path(normalization_file)
    if not path.is_file():
        raise FileNotFoundError(f"Normalization statistics file is missing: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid normalization JSON in {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Normalization statistics must be a JSON object: {path}")

    def validated_channels(name: str) -> list[float]:
        values = payload.get(name)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"Normalization field {name!r} must contain exactly 3 RGB values: {path}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError(f"Normalization field {name!r} must contain only numbers: {path}")
        channels = [float(value) for value in values]
        if not all(math.isfinite(value) for value in channels):
            raise ValueError(f"Normalization field {name!r} contains a non-finite value: {path}")
        return channels

    mean = validated_channels("mean")
    std = validated_channels("std")
    if any(value < 0.0 or value > 1.0 for value in mean):
        raise ValueError(f"Normalization mean values must be in [0, 1]: {path}")
    if any(value <= 0.0 for value in std):
        raise ValueError(f"Normalization std values must be positive: {path}")
    if payload.get("estimation_split") not in (None, "train"):
        raise ValueError(f"Normalization statistics must be estimated from the train split: {path}")
    return mean, std


def get_data_transforms(
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return bottleneck augmentation and deterministic eval transforms.

    Dataset preparation owns deterministic resizing/cropping. The training
    transform keeps the legacy on-the-fly augmentation policy and intentionally
    does not resize or crop again.
    """
    transform_train = transforms.Compose(
        [
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    transform_eval = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transform_train, transform_eval


def _split_dir(root: Path, split: str) -> Path:
    candidate = root / split
    if candidate.is_dir():
        return candidate
    if split == "val":
        legacy = root / "valid"
        if legacy.is_dir():
            return legacy
    raise FileNotFoundError(f"Required processed split directory is missing: {candidate}")


def _assert_class_mapping_equal(datasets: Iterable[ImageFolder]) -> None:
    iterator = iter(datasets)
    first = next(iterator)
    expected = first.class_to_idx
    for dataset in iterator:
        if dataset.class_to_idx != expected:
            raise RuntimeError(
                "Processed train/val/test splits have different class_to_idx mappings; "
                "rerun deterministic dataset preparation before training."
            )


def _verify_224_rgb(dataset: ImageFolder, split_name: str) -> None:
    """Fail fast if processed images violate the 224x224 RGB contract."""
    for path, _class_index in dataset.samples:
        with Image.open(path) as image:
            if image.size != (IMAGE_SIZE, IMAGE_SIZE) or image.mode != "RGB":
                raise RuntimeError(
                    f"Processed {split_name} image violates the {IMAGE_SIZE}x{IMAGE_SIZE} RGB contract: "
                    f"{path} has size={image.size}, mode={image.mode}."
                )


def load_processed_bottleneck_datasets(
    data_root: str | os.PathLike[str],
    *,
    normalization_file: str | os.PathLike[str],
    verify_image_contract: bool = True,
) -> tuple[ImageFolder, ImageFolder, ImageFolder, int, dict[str, int]]:
    """Load processed train/val/test ImageFolder datasets for bottleneck runs."""
    root = Path(data_root)
    train_dir = _split_dir(root, "train")
    val_dir = _split_dir(root, "val")
    test_dir = _split_dir(root, "test")
    mean, std = load_normalization_statistics(normalization_file)
    transform_train, transform_eval = get_data_transforms(mean, std)

    train_dataset = ImageFolder(root=str(train_dir), transform=transform_train)
    val_dataset = ImageFolder(root=str(val_dir), transform=transform_eval)
    test_dataset = ImageFolder(root=str(test_dir), transform=transform_eval)
    _assert_class_mapping_equal([train_dataset, val_dataset, test_dataset])

    if verify_image_contract:
        _verify_224_rgb(train_dataset, "train")
        _verify_224_rgb(val_dataset, "val")
        _verify_224_rgb(test_dataset, "test")

    num_classes = len(train_dataset.classes)
    return train_dataset, val_dataset, test_dataset, num_classes, dict(train_dataset.class_to_idx)


def make_bottleneck_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int | None,
    generator: torch.Generator,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create fair DataLoaders with a dedicated ordering generator."""
    if num_workers is None:
        num_workers = _default_num_workers()

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": dataloader_worker_init_fn,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    eval_kwargs = dict(loader_kwargs)
    eval_kwargs["worker_init_fn"] = dataloader_worker_init_fn
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **eval_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **eval_kwargs)
    return train_loader, val_loader, test_loader


# Backward-compatible legacy names used by run_bottleneck_experiment.py.
def load_dataset_folder(
    data_dir: str = "../dataset",
    *,
    normalization_file: str | os.PathLike[str],
):
    """Load legacy train/valid folders; new code should use load_processed_bottleneck_datasets."""
    mean, std = load_normalization_statistics(normalization_file)
    transform_train, transform_eval = get_data_transforms(mean, std)
    train_dataset = ImageFolder(root=str(_split_dir(Path(data_dir), "train")), transform=transform_train)
    val_dataset = ImageFolder(root=str(_split_dir(Path(data_dir), "val")), transform=transform_eval)
    return train_dataset, val_dataset, len(train_dataset.classes)


def make_dataloaders_folder(trainset, testset, batch_size: int, num_workers: int | None = None):
    """Create legacy train/validation loaders."""
    generator = torch.Generator()
    generator.manual_seed(0)
    train_loader, val_loader, _ = make_bottleneck_dataloaders(
        trainset,
        testset,
        testset,
        batch_size=batch_size,
        num_workers=num_workers,
        generator=generator,
    )
    return train_loader, val_loader
