from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def compute_statistics(
    train_dir: Path,
    batch_size: int,
    num_workers: int,
) -> dict[str, object]:
    """Calculate per-channel population mean and std for an ImageFolder train split."""

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory does not exist: {train_dir}")

    if not train_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory, received: {train_dir}")

    # No random augmentation and no normalization.
    # The statistics are calculated from the prepared training images.
    dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=transforms.ToTensor(),
    )

    if len(dataset) == 0:
        raise ValueError(f"No images were found in: {train_dir}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(3, dtype=torch.float64)

    total_pixels_per_channel = 0

    for images, _ in loader:
        # Shape: [batch_size, channels, height, width]
        images = images.to(dtype=torch.float64)

        channel_sum += images.sum(dim=(0, 2, 3))
        channel_squared_sum += images.square().sum(dim=(0, 2, 3))

        batch_size_actual, _, height, width = images.shape
        total_pixels_per_channel += batch_size_actual * height * width

    mean = channel_sum / total_pixels_per_channel

    # Population variance:
    # E[X^2] - E[X]^2
    variance = (
        channel_squared_sum / total_pixels_per_channel
        - mean.square()
    )

    # Protect against very small negative values caused by floating-point error.
    variance = torch.clamp(variance, min=0.0)
    std = torch.sqrt(variance)

    return {
        "train_directory": str(train_dir.resolve()),
        "number_of_images": len(dataset),
        "number_of_classes": len(dataset.classes),
        "pixel_value_range": [0.0, 1.0],
        "mean": [float(value) for value in mean],
        "std": [float(value) for value in std],
        "estimation_split": "train",
        "random_augmentation_used": False,
        "population_standard_deviation": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate RGB mean and standard deviation from an already "
            "prepared ImageFolder training split."
        )
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        required=True,
        help="Path to the prepared training directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to the output JSON file.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")

    statistics = compute_statistics(
        train_dir=args.train_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(statistics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(statistics, indent=2))
    print(f"\nSaved normalization statistics to: {args.output}")


if __name__ == "__main__":
    main()