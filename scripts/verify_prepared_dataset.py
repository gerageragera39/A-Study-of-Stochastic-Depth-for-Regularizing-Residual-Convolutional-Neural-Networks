#!/usr/bin/env python3
"""Verify a prepared thesis dataset and persist a structured report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_CLASSES = {
    "cifar100": 100,
    "caltech256": 256,
    "google4": 4,
    "oxford102": 102,
    "stanford120": 120,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def load_cifar_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def verify_cifar(data_root: Path, split_dir: Path, class_to_idx: dict[str, int], config: dict[str, Any]) -> tuple[dict[str, int], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    pickle_root = data_root / "cifar-100-python"
    required = [pickle_root / name for name in ("train", "test", "meta")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return {}, [f"Missing CIFAR pickle files: {missing}"], warnings
    train = load_cifar_pickle(pickle_root / "train")
    test = load_cifar_pickle(pickle_root / "test")
    train_data = np.asarray(train.get("data") if "data" in train else train[b"data"])
    test_data = np.asarray(test.get("data") if "data" in test else test[b"data"])
    train_labels = np.asarray(train.get("fine_labels") or train[b"fine_labels"])
    test_labels = np.asarray(test.get("fine_labels") or test[b"fine_labels"])
    train_idx = np.load(split_dir / "train_indices.npy")
    val_idx = np.load(split_dir / "val_indices.npy")
    if train_data.shape != (50000, 3072) or test_data.shape != (10000, 3072):
        errors.append(f"Unexpected CIFAR array shapes: train={train_data.shape}, test={test_data.shape}")
    if len(train_idx) != 45000 or len(val_idx) != 5000 or len(test_labels) != 10000:
        errors.append(f"Unexpected CIFAR split counts: train={len(train_idx)}, val={len(val_idx)}, test={len(test_labels)}")
    if set(map(int, train_idx)) & set(map(int, val_idx)):
        errors.append("CIFAR train and validation indices overlap")
    if set(map(int, train_idx)) | set(map(int, val_idx)) != set(range(50000)):
        errors.append("CIFAR train/validation indices do not cover official train exactly")
    train_counts = Counter(int(train_labels[index]) for index in train_idx)
    val_counts = Counter(int(train_labels[index]) for index in val_idx)
    if set(train_counts.values()) != {450} or set(val_counts.values()) != {50}:
        errors.append("CIFAR split is not exactly 450/50 per class")
    if len(class_to_idx) != 100 or set(train_labels) != set(range(100)) or set(test_labels) != set(range(100)):
        errors.append("CIFAR class mapping or label range is invalid")
    if not config.get("official_test_preserved_unchanged"):
        errors.append("split_config does not confirm untouched official CIFAR test")
    warnings.append("CIFAR exact-image anomalies are diagnostic-only by benchmark policy.")
    return {"train": len(train_idx), "val": len(val_idx), "test": len(test_labels)}, errors, warnings


def resolve_manifest_path(repo: Path, data_root: Path, row: dict[str, str]) -> Path:
    configured = repo / row["processed_relative_path"]
    if configured.exists():
        return configured
    return data_root / row["split"] / row["class_name"] / Path(row["processed_relative_path"]).name


def verify_folder_dataset(
    dataset: str,
    repo: Path,
    data_root: Path,
    split_dir: Path,
    class_to_idx: dict[str, int],
    config: dict[str, Any],
    verify_hashes: bool,
    workers: int,
) -> tuple[dict[str, int], list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}
    rows = list(csv.DictReader((split_dir / "split_manifest.csv").open(newline="", encoding="utf-8")))
    split_counts = Counter(row["split"] for row in rows)
    paths_by_split: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    classes_by_split: dict[str, set[str]] = defaultdict(set)
    unreadable: list[str] = []
    bad_dimensions: list[str] = []
    bad_modes: list[str] = []
    bad_hashes: list[str] = []
    missing_files: list[str] = []
    image_rows: list[dict[str, str]] = []
    for row in rows:
        split = row["split"]
        paths_by_split[split].add(row["processed_relative_path"])
        hashes_by_split[split].add(row["source_sha256"])
        classes_by_split[split].add(row["class_name"])
        try:
            index = int(row["class_index"])
        except ValueError:
            errors.append(f"Invalid class index in manifest: {row}")
            continue
        if class_to_idx.get(row["class_name"]) != index or not 0 <= index < len(class_to_idx):
            errors.append(f"Manifest class mapping mismatch: {row['class_name']} -> {index}")
        image_rows.append(row)

    def inspect_row(row: dict[str, str]) -> tuple[str | None, str | None, str | None, str | None, str | None]:
        path = resolve_manifest_path(repo, data_root, row)
        if not path.is_file():
            return row["processed_relative_path"], None, None, None, None
        unreadable_error = None
        bad_mode = None
        bad_dimension = None
        bad_hash = None
        try:
            with Image.open(path) as image:
                image.load()
                if image.mode != "RGB":
                    bad_mode = row["processed_relative_path"]
                if image.size != (224, 224):
                    bad_dimension = f"{row['processed_relative_path']}:{image.size}"
        except Exception as exc:  # report all decoder failures together
            unreadable_error = f"{row['processed_relative_path']}:{type(exc).__name__}:{exc}"
        if verify_hashes:
            expected = row.get("processed_sha256") or row["source_sha256"]
            if sha256_file(path) != expected:
                bad_hash = row["processed_relative_path"]
        return None, unreadable_error, bad_mode, bad_dimension, bad_hash

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for missing, unreadable_error, bad_mode, bad_dimension, bad_hash in executor.map(inspect_row, image_rows, chunksize=32):
            if missing:
                missing_files.append(missing)
            if unreadable_error:
                unreadable.append(unreadable_error)
            if bad_mode:
                bad_modes.append(bad_mode)
            if bad_dimension:
                bad_dimensions.append(bad_dimension)
            if bad_hash:
                bad_hashes.append(bad_hash)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if paths_by_split[left] & paths_by_split[right]:
            errors.append(f"Processed paths overlap between {left} and {right}")
    hash_overlaps = {
        f"{left}_{right}": len(hashes_by_split[left] & hashes_by_split[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    if any(hash_overlaps.values()):
        if dataset == "stanford120" and config.get("split_source") == "official":
            if hash_overlaps["train_val"]:
                errors.append(f"Stanford custom train/validation hashes overlap: {hash_overlaps['train_val']}")
            official_overlaps = {key: value for key, value in hash_overlaps.items() if "test" in key and value}
            if official_overlaps:
                warnings.append(f"Official Stanford train-or-validation/test exact-image anomalies preserved diagnostically: {official_overlaps}")
        else:
            errors.append(f"Exact image hashes overlap across splits: {hash_overlaps}")
    expected_classes = set(class_to_idx)
    for split in ("train", "val", "test"):
        missing_classes = expected_classes - classes_by_split[split]
        if missing_classes:
            errors.append(f"{split} is missing {len(missing_classes)} classes")
    if missing_files:
        errors.append(f"Missing processed files: {len(missing_files)}; examples={missing_files[:5]}")
    if unreadable:
        errors.append(f"Unreadable processed images: {len(unreadable)}; examples={unreadable[:5]}")
    if bad_modes:
        errors.append(f"Non-RGB processed images: {len(bad_modes)}; examples={bad_modes[:5]}")
    if bad_dimensions:
        errors.append(f"Unexpected processed dimensions: {len(bad_dimensions)}; examples={bad_dimensions[:5]}")
    if bad_hashes:
        errors.append(f"Checksum mismatches: {len(bad_hashes)}; examples={bad_hashes[:5]}")
    if dataset == "google4" and "undefined/NaN" not in config.get("top5_policy", ""):
        errors.append("Google-4 top-5 policy is not disabled")
    if dataset == "stanford120":
        if split_counts["test"] != 8580 or config.get("split_source") != "official":
            errors.append(f"Stanford official test must contain 8580 images; found {split_counts['test']}")
    if dataset == "oxford102":
        if split_counts["test"] != 819 or config.get("test_was_resplit") is not False:
            errors.append("Oxford official test was not demonstrably preserved")
    details.update(
        {
            "manifest_rows": len(rows),
            "hash_overlaps": hash_overlaps,
            "missing_files": len(missing_files),
            "unreadable_images": len(unreadable),
            "non_rgb_images": len(bad_modes),
            "unexpected_dimensions": len(bad_dimensions),
            "checksum_mismatches": len(bad_hashes),
        }
    )
    return dict(split_counts), errors, warnings, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(EXPECTED_CLASSES))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--verify-hashes", action="store_true", help="Recompute every processed-file checksum")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Parallel image verification workers")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    data_root = args.data_root if args.data_root.is_absolute() else repo / args.data_root
    split_dir = args.split_dir if args.split_dir.is_absolute() else repo / args.split_dir
    required = ["split_manifest.csv", "split_summary.csv", "class_to_idx.json", "split_config.json"]
    missing_metadata = [name for name in required if not (split_dir / name).is_file()]
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}
    split_counts: dict[str, int] = {}
    if missing_metadata:
        errors.append(f"Missing split metadata: {missing_metadata}")
    else:
        class_to_idx = load_json(split_dir / "class_to_idx.json")
        config = load_json(split_dir / "split_config.json")
        expected = EXPECTED_CLASSES[args.dataset]
        if len(class_to_idx) != expected or sorted(class_to_idx.values()) != list(range(expected)):
            errors.append(f"Expected contiguous mapping for {expected} classes; found {len(class_to_idx)}")
        if args.dataset == "cifar100":
            split_counts, new_errors, new_warnings = verify_cifar(data_root, split_dir, class_to_idx, config)
            errors.extend(new_errors)
            warnings.extend(new_warnings)
        else:
            split_counts, new_errors, new_warnings, details = verify_folder_dataset(
                args.dataset, repo, data_root, split_dir, class_to_idx, config, args.verify_hashes, args.workers
            )
            errors.extend(new_errors)
            warnings.extend(new_warnings)
    report = {
        "dataset": args.dataset,
        "status": "passed" if not errors else "failed",
        "data_root": str(data_root),
        "split_dir": str(split_dir),
        "expected_model_output_classes": EXPECTED_CLASSES[args.dataset],
        "split_counts": split_counts,
        "hash_verification_enabled": args.verify_hashes,
        "errors": errors,
        "warnings": warnings,
        "details": details,
    }
    write_report(split_dir / "verification_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
