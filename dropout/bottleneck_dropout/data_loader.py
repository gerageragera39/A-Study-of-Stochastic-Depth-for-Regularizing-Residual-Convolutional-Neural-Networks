"""Data loading utilities for folder-structured image datasets."""

import os

import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _default_num_workers() -> int:
    """Choose a conservative default number of DataLoader workers."""
    cpu_count = os.cpu_count() or 2
    return max(0, min(8, cpu_count // 2))


def get_data_transforms():
    """Return augmentation and normalization transforms for 224 x 224 images."""
    transform_train = transforms.Compose(
        [
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return transform_train, transform_test


def load_dataset_folder(data_dir: str = "../dataset"):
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

    transform_train, transform_test = get_data_transforms()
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
