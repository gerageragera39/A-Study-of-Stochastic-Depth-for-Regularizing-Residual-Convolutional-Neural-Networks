from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from torchvision.transforms import Normalize

from bottleneck_resnet_model.data_loader import get_data_transforms as get_bottleneck_transforms
from bottleneck_resnet_model.data_loader import load_normalization_statistics
from cifar_model.data_loader import get_data_transforms, validate_cifar100_indices
from scripts.prepare_datasets import (
    ImageRecord,
    allocate_counts,
    deduplicate_records,
    deterministic_class_mapping,
    split_cifar_indices,
    split_groups_stratified,
    validate_duplicates,
)


def _record(path: str, cls: str, sha: str) -> ImageRecord:
    return ImageRecord(
        source_path=__import__("pathlib").Path(path),
        original_relative_path=path,
        class_name=cls,
        source_sha256=sha,
    )


def test_split_groups_stratified_keeps_exact_duplicates_in_one_split() -> None:
    records = [
        _record("raw/a/dup_1.jpg", "a", "same-a"),
        _record("raw/a/dup_2.jpg", "a", "same-a"),
        _record("raw/a/unique_1.jpg", "a", "unique-a-1"),
        _record("raw/a/unique_2.jpg", "a", "unique-a-2"),
        _record("raw/a/unique_3.jpg", "a", "unique-a-3"),
        _record("raw/b/dup_1.jpg", "b", "same-b"),
        _record("raw/b/dup_2.jpg", "b", "same-b"),
        _record("raw/b/unique_1.jpg", "b", "unique-b-1"),
        _record("raw/b/unique_2.jpg", "b", "unique-b-2"),
        _record("raw/b/unique_3.jpg", "b", "unique-b-3"),
    ]

    split_groups_stratified(records, {"train": 0.5, "val": 0.25, "test": 0.25}, seed=42)

    for sha in {r.source_sha256 for r in records}:
        assert len({r.split for r in records if r.source_sha256 == sha}) == 1
    assert {r.split for r in records} == {"train", "val", "test"}


def test_split_groups_stratified_is_deterministic_for_same_seed() -> None:
    left = [_record(f"raw/a/{i}.jpg", "a", f"sha-{i}") for i in range(12)]
    right = [_record(f"raw/a/{i}.jpg", "a", f"sha-{i}") for i in range(12)]

    split_groups_stratified(left, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=123)
    split_groups_stratified(right, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=123)

    assert [(r.original_relative_path, r.split) for r in left] == [(r.original_relative_path, r.split) for r in right]


def test_split_groups_stratified_allocates_singletons_by_image_count() -> None:
    records = [_record(f"raw/a/{i}.jpg", "a", f"sha-{i}") for i in range(20)]

    split_groups_stratified(records, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=42)

    counts = {name: sum(record.split == name for record in records) for name in ("train", "val", "test")}
    assert counts == {"train": 14, "val": 3, "test": 3}


def test_validate_duplicates_reports_cross_label_conflicts() -> None:
    records = [_record("raw/a/x.jpg", "a", "same"), _record("raw/b/x.jpg", "b", "same")]

    duplicates, conflicts = validate_duplicates(records)

    assert duplicates == []
    assert len(conflicts) == 1
    assert conflicts[0]["classes"] == ["a", "b"]


def test_deduplication_keeps_one_same_label_and_excludes_whole_conflict_group() -> None:
    records = [
        _record("raw/a/first.jpg", "a", "same-label"),
        _record("raw/a/second.jpg", "a", "same-label"),
        _record("raw/a/conflict.jpg", "a", "conflict"),
        _record("raw/b/conflict.jpg", "b", "conflict"),
    ]

    kept, duplicate_exclusions, conflict_exclusions = deduplicate_records(records)

    assert [record.original_relative_path for record in kept] == ["raw/a/first.jpg"]
    assert [row["source_relative_path"] for row in duplicate_exclusions] == ["raw/a/second.jpg"]
    assert {row["source_relative_path"] for row in conflict_exclusions} == {"raw/a/conflict.jpg", "raw/b/conflict.jpg"}


def test_cifar_split_is_deterministic_exact_and_preserves_all_official_train_samples() -> None:
    labels = np.repeat(np.arange(100), 500)

    first_train, first_val = split_cifar_indices(labels, 450, 50, seed=42)
    second_train, second_val = split_cifar_indices(labels, 450, 50, seed=42)

    assert first_train == second_train
    assert first_val == second_val
    assert len(first_train) == 45_000
    assert len(first_val) == 5_000
    assert set(first_train).isdisjoint(first_val)
    assert set(first_train) | set(first_val) == set(range(50_000))


def test_allocate_counts_preserves_total_and_non_empty_splits_when_feasible() -> None:
    counts = allocate_counts(7, {"train": 0.7, "val": 0.15, "test": 0.15})

    assert sum(counts.values()) == 7
    assert all(count >= 1 for count in counts.values())


def test_deterministic_class_mapping_uses_numeric_prefix_order() -> None:
    assert deterministic_class_mapping(["10.foo", "2.bar", "abc"]) == {"2.bar": 0, "10.foo": 1, "abc": 2}


def test_cifar_indices_require_official_train_validation_split_without_overlap() -> None:
    train_indices = np.arange(45_000)
    val_indices = np.arange(45_000, 50_000)

    validate_cifar100_indices(train_indices, val_indices)

    with pytest.raises(ValueError, match="45,000 train and 5,000 val"):
        validate_cifar100_indices(train_indices[:-1], val_indices)
    with pytest.raises(ValueError, match="overlap"):
        validate_cifar100_indices(train_indices, np.arange(44_999, 49_999))


def test_cifar_train_and_eval_transforms_are_separate_objects_with_distinct_augmentation() -> None:
    train_transform, eval_transform = get_data_transforms()

    assert train_transform is not eval_transform
    assert any(step.__class__.__name__ == "RandomCrop" for step in train_transform.transforms)
    assert any(step.__class__.__name__ == "RandomHorizontalFlip" for step in train_transform.transforms)
    assert not any(step.__class__.__name__.startswith("Random") for step in eval_transform.transforms)


@pytest.mark.parametrize("dataset", ["caltech256", "google4", "oxford102", "stanford120"])
def test_bottleneck_transforms_use_each_dataset_normalization_json(tmp_path, dataset: str) -> None:
    normalization_file = tmp_path / "splits" / dataset / "normalization.json"
    normalization_file.parent.mkdir(parents=True)
    normalization_file.write_text(
        '{"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6], "estimation_split": "train"}',
        encoding="utf-8",
    )
    mean, std = load_normalization_statistics(normalization_file)

    train_transform, eval_transform = get_bottleneck_transforms(mean, std)
    train_normalize = next(step for step in train_transform.transforms if isinstance(step, Normalize))
    eval_normalize = next(step for step in eval_transform.transforms if isinstance(step, Normalize))

    assert list(train_normalize.mean) == mean
    assert list(train_normalize.std) == std
    assert list(eval_normalize.mean) == mean
    assert list(eval_normalize.std) == std


def test_bottleneck_normalization_rejects_non_positive_std(tmp_path) -> None:
    normalization_file = tmp_path / "normalization.json"
    normalization_file.write_text(
        '{"mean": [0.1, 0.2, 0.3], "std": [0.4, 0.0, 0.6], "estimation_split": "train"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="std values must be positive"):
        load_normalization_statistics(normalization_file)
