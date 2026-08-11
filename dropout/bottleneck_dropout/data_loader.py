"""Data loading utilities for folder-structured image datasets."""

import json
import math
import os
from pathlib import Path
from typing import Sequence

import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


IMAGE_SIZE = 224


def _default_num_workers() -> int:
    """Choose a conservative default number of DataLoader workers."""
    cpu_count = os.cpu_count() or 2
    return max(0, min(8, cpu_count // 2))


def load_normalization_statistics(normalization_file: str | os.PathLike[str]) -> tuple[list[float], list[float]]:
    """Load validated RGB statistics computed from a dataset's training split."""
    path = Path(normalization_file)
    if not path.is_file():
        raise FileNotFoundError(f"Normalization statistics file is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid normalization JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Normalization statistics must be a JSON object: {path}")

    def channels(name: str) -> list[float]:
        values = payload.get(name)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"Normalization field {name!r} must contain exactly 3 RGB values: {path}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError(f"Normalization field {name!r} must contain only numbers: {path}")
        result = [float(value) for value in values]
        if not all(math.isfinite(value) for value in result):
            raise ValueError(f"Normalization field {name!r} contains a non-finite value: {path}")
        return result

    mean = channels("mean")
    std = channels("std")
    if any(value < 0.0 or value > 1.0 for value in mean):
        raise ValueError(f"Normalization mean values must be in [0, 1]: {path}")
    if any(value <= 0.0 for value in std):
        raise ValueError(f"Normalization std values must be positive: {path}")
    if payload.get("estimation_split") not in (None, "train"):
        raise ValueError(f"Normalization statistics must be estimated from the train split: {path}")
    return mean, std


def get_data_transforms(mean: Sequence[float], std: Sequence[float]):
    """Return augmentation and dataset-specific normalization transforms."""
    transform_train = transforms.Compose(
        [
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return transform_train, transform_test


def load_dataset_folder(
    data_dir: str = "../dataset",
    *,
    normalization_file: str | os.PathLike[str],
):
    """Load a dataset with ``train`` and ``valid`` subdirectories.

    Args:
        data_dir: Root directory containing ``train`` and ``valid`` folders, each
            organized according to the ``torchvision.datasets.ImageFolder`` class
            convention.

    Returns:
        ``(train_dataset, validation_dataset, num_classes)``.
    """
    print("Loading folder-structured image dataset...")
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")
    if not os.path.isdir(train_dir):
        raise RuntimeError(f"Training directory does not exist: {train_dir}")
    if not os.path.isdir(valid_dir):
        raise RuntimeError(f"Validation directory does not exist: {valid_dir}")

    mean, std = load_normalization_statistics(normalization_file)
    transform_train, transform_test = get_data_transforms(mean, std)
    train_dataset = ImageFolder(root=train_dir, transform=transform_train)
    test_dataset = ImageFolder(root=valid_dir, transform=transform_test)
    num_classes = len(train_dataset.classes)

    print("Dataset loaded:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(test_dataset)}")
    print(f"  Number of classes: {num_classes}")
    return train_dataset, test_dataset, num_classes


def make_dataloaders_folder(trainset, testset, batch_size: int, num_workers: int | None = None):
    """Create DataLoaders for folder-structured image datasets."""
    if num_workers is None:
        num_workers = _default_num_workers()
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, **loader_kwargs)
    return trainloader, testloader
