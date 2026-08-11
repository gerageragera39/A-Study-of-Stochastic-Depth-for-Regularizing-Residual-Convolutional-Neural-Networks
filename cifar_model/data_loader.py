"""Data loading utilities for CIFAR-100 experiments."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset

from experiment_utils import dataloader_worker_init_fn
from PIL import Image

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def default_num_workers() -> int:
    """Choose workers from SLURM_CPUS_PER_TASK when available."""
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        try:
            return max(0, int(slurm_cpus))
        except ValueError:
            pass
    cpu_count = os.cpu_count() or 2
    return max(0, min(8, cpu_count // 2))


def get_data_transforms():
    """Return CIFAR-100 training and deterministic evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )
    return train_transform, eval_transform


class IndexedCIFAR100(Dataset):
    """Local CIFAR-100 reader supporting official and already-extracted layouts.

    The dataset never downloads files. It accepts either the torchvision layout
    ``<root>/cifar-100-python/{train,test,meta}`` or an extracted directory that
    directly contains ``train``, ``test`` and ``meta``.
    """

    def __init__(self, root: str | Path, *, train: bool, transform: Any = None, indices: np.ndarray | list[int] | None = None) -> None:
        self.root = Path(root)
        self.train = train
        self.transform = transform
        base = self._find_base_dir(self.root)
        file_name = "train" if train else "test"
        data_path = base / file_name
        meta_path = base / "meta"
        if not data_path.exists() or not meta_path.exists():
            raise RuntimeError(
                f"CIFAR-100 files were not found under {root}. Expected train/test/meta or cifar-100-python/train/test/meta."
            )
        with data_path.open("rb") as handle:
            entry = pickle.load(handle, encoding="latin1")
        with meta_path.open("rb") as handle:
            meta = pickle.load(handle, encoding="latin1")
        self.data = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets = list(entry["fine_labels"])
        self.classes = list(meta["fine_label_names"])
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.classes)}
        self.indices = np.asarray(indices, dtype=np.int64) if indices is not None else np.arange(len(self.targets), dtype=np.int64)
        if len(self.indices) == 0:
            raise ValueError("CIFAR-100 index selection is empty.")
        if self.indices.min() < 0 or self.indices.max() >= len(self.targets):
            raise ValueError("CIFAR-100 split indices are outside the official train set bounds.")

    @staticmethod
    def _find_base_dir(root: Path) -> Path:
        candidates = [root / "cifar-100-python", root]
        for candidate in candidates:
            if (candidate / "train").exists() and (candidate / "test").exists() and (candidate / "meta").exists():
                return candidate
        return root / "cifar-100-python"

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        official_index = int(self.indices[item])
        image = Image.fromarray(self.data[official_index])
        target = int(self.targets[official_index])
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def load_cifar100_split_indices(split_dir: str | Path = "data/splits/cifar100") -> tuple[np.ndarray, np.ndarray]:
    """Load deterministic CIFAR train/validation indices created by preparation."""
    split_path = Path(split_dir)
    train_path = split_path / "train_indices.npy"
    val_path = split_path / "val_indices.npy"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing CIFAR split indices in {split_path}. Run scripts/prepare_datasets.py --dataset cifar100 before training."
        )
    train_indices = np.load(train_path)
    val_indices = np.load(val_path)
    validate_cifar100_indices(train_indices, val_indices)
    return train_indices, val_indices


def validate_cifar100_indices(train_indices: np.ndarray, val_indices: np.ndarray) -> None:
    """Validate the required 45,000 / 5,000 official-train split."""
    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)
    if len(train_indices) != 45_000 or len(val_indices) != 5_000:
        raise ValueError(f"CIFAR-100 split must be 45,000 train and 5,000 val, got {len(train_indices)} and {len(val_indices)}.")
    if train_indices.min() < 0 or val_indices.min() < 0 or train_indices.max() >= 50_000 or val_indices.max() >= 50_000:
        raise ValueError("CIFAR-100 train/validation indices must refer only to the official 50,000-image train set.")
    overlap = np.intersect1d(train_indices, val_indices)
    if len(overlap):
        raise ValueError(f"CIFAR-100 train/validation split overlap contains {len(overlap)} indices.")


def create_cifar100_datasets(data_dir: str | Path, split_dir: str | Path = "data/splits/cifar100"):
    """Create independent torchvision objects for train, validation and test.

    The two official-training objects intentionally have different transforms;
    wrapping one shared dataset in two ``Subset`` objects would make validation
    inherit stochastic training augmentation.
    """
    train_transform, eval_transform = get_data_transforms()
    train_indices, val_indices = load_cifar100_split_indices(split_dir)
    train_base = torchvision.datasets.CIFAR100(root=str(data_dir), train=True, transform=train_transform, download=False)
    val_base = torchvision.datasets.CIFAR100(root=str(data_dir), train=True, transform=eval_transform, download=False)
    test_dataset = torchvision.datasets.CIFAR100(root=str(data_dir), train=False, transform=eval_transform, download=False)
    if train_base.class_to_idx != val_base.class_to_idx or train_base.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("CIFAR-100 class_to_idx differs across train, validation and test objects.")
    train_dataset = Subset(train_base, train_indices.tolist())
    val_dataset = Subset(val_base, val_indices.tolist())
    return train_dataset, val_dataset, test_dataset


def load_cifar100_official_test(data_dir: str | Path) -> Dataset:
    """Load only the untouched official test set with evaluation transforms."""
    _, eval_transform = get_data_transforms()
    return torchvision.datasets.CIFAR100(root=str(data_dir), train=False, transform=eval_transform, download=False)


def make_cifar100_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int | None,
    generator: torch.Generator,
):
    """Create deterministic DataLoaders for one atomic CIFAR run."""
    if num_workers is None:
        num_workers = default_num_workers()

    loader_kwargs: dict[str, Any] = {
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
        drop_last=False,
        **loader_kwargs,
    )
    eval_kwargs = dict(loader_kwargs)
    eval_kwargs.pop("worker_init_fn", None)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False, **eval_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False, **eval_kwargs)
    return train_loader, val_loader, test_loader


class SyntheticCIFAR100(Dataset):
    """Small deterministic in-memory CIFAR-like dataset for smoke tests."""

    def __init__(self, size: int, *, transform: Any = None, num_classes: int = 100, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.data = rng.integers(0, 256, size=(size, 32, 32, 3), dtype=np.uint8)
        self.targets = [int(i % num_classes) for i in range(size)]
        self.classes = [f"class_{i:03d}" for i in range(num_classes)]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


def create_synthetic_cifar100_datasets(train_size: int = 32, val_size: int = 16, test_size: int = 16):
    """Create separate synthetic train/validation/test datasets for smoke tests."""
    train_transform, eval_transform = get_data_transforms()
    return (
        SyntheticCIFAR100(train_size, transform=train_transform, seed=11),
        SyntheticCIFAR100(val_size, transform=eval_transform, seed=12),
        SyntheticCIFAR100(test_size, transform=eval_transform, seed=13),
    )


# Backward-compatible wrappers for legacy scripts.
def load_cifar100_dataset(data_dir: str = "./data"):
    """Load official train/test objects with the legacy transform contract."""
    train_transform, eval_transform = get_data_transforms()
    return IndexedCIFAR100(data_dir, train=True, transform=train_transform), IndexedCIFAR100(data_dir, train=False, transform=eval_transform)


def make_dataloaders(trainset, testset, batch_size: int, num_workers: int | None = None):
    """Create legacy train/test DataLoaders without validation split."""
    generator = torch.Generator()
    generator.manual_seed(0)
    if num_workers is None:
        num_workers = default_num_workers()
    kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": dataloader_worker_init_fn,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, generator=generator, **kwargs)
    eval_kwargs = dict(kwargs)
    eval_kwargs.pop("worker_init_fn", None)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, **eval_kwargs)
    return train_loader, test_loader
