"""Data loading utilities for CIFAR-100 experiments."""

import os

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def _default_num_workers() -> int:
    """Choose a conservative default number of DataLoader workers."""
    cpu_count = os.cpu_count() or 2
    return max(0, min(8, cpu_count // 2))


def get_data_transforms():
    """Return the training and test transformations used for CIFAR-100."""
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )

    return transform_train, transform_test


def load_cifar100_dataset(data_dir: str = "./data"):
    """Load CIFAR-100 from an existing local directory.

    The function deliberately does not download data.  This makes cluster jobs
    reproducible and avoids network-dependent behavior during experiments.
    """
    print("Loading CIFAR-100 dataset...")
    transform_train, transform_test = get_data_transforms()

    if not os.path.exists(data_dir):
        raise RuntimeError(f"CIFAR-100 data directory does not exist: {data_dir}")

    print(f"Using existing CIFAR-100 data in: {data_dir}")
    trainset = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=False, transform=transform_train)
    testset = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=False, transform=transform_test)

    print(f"CIFAR-100 loaded: train={len(trainset)}, test={len(testset)}")
    return trainset, testset


def make_dataloaders(trainset, testset, batch_size: int, num_workers: int | None = None):
    """Create DataLoaders for the CIFAR-100 training and test splits."""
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
