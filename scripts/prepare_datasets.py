#!/usr/bin/env python3
"""Deterministic dataset preparation for thesis experiments.

This script never mutates raw data. It creates split metadata under data/splits
and processed ImageFolder-compatible copies/links under data/processed for the
large-image datasets. CIFAR-100 remains in its official pickle format and only
receives deterministic train/validation index files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError

try:  # Stanford metadata support; scipy is already present in the current env.
    from scipy.io import loadmat
except Exception:  # pragma: no cover - covered by runtime message, not unit tests.
    loadmat = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"}
CONFIG_PATH = Path("configs/datasets.yaml")
SPLITS = ("train", "val", "test")


@dataclass
class ImageRecord:
    source_path: Path
    original_relative_path: str
    class_name: str
    class_index: int = -1
    split: str = ""
    source_sha256: str = ""
    processed_relative_path: str = ""
    processed_sha256: str = ""
    original_mode: str = ""
    original_size: tuple[int, int] | None = None
    readable: bool = True
    error: str = ""
    needs_processing: bool = True
    source_split: str = ""


@dataclass
class DatasetResult:
    dataset: str
    ok: bool
    dry_run: bool
    records: list[ImageRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    corrupt: list[dict[str, Any]] = field(default_factory=list)
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    label_conflicts: list[dict[str, Any]] = field(default_factory=list)
    class_to_idx: dict[str, int] = field(default_factory=dict)
    split_config: dict[str, Any] = field(default_factory=dict)


def rel(path: Path, root: Path) -> str:
    """Return a project-relative POSIX path without repeatedly resolving root."""
    try:
        return path.relative_to(root).as_posix()
    except Exception:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except Exception:
            return os.path.relpath(path, root).replace(os.sep, "/")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict[str, Any]:
    # The file is JSON-compatible YAML on purpose to avoid a PyYAML dependency.
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def image_info(path: Path) -> tuple[bool, str, tuple[int, int] | None, str]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return True, img.mode, img.size, ""
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, "", None, f"{type(exc).__name__}: {exc}"


def iter_image_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def sanitize_component(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").strip()


def class_sort_key(name: str) -> tuple[int, Any]:
    prefix = name.split(".", 1)[0]
    if prefix.isdigit():
        return (0, int(prefix), name)
    if name.isdigit():
        return (0, int(name), name)
    return (1, name)


def deterministic_class_mapping(classes: Iterable[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(sorted(set(classes), key=class_sort_key))}


def allocate_counts(n: int, ratios: dict[str, float]) -> dict[str, int]:
    names = list(ratios)
    raw = {k: n * ratios[k] for k in names}
    counts = {k: int(math.floor(raw[k])) for k in names}
    remainder = n - sum(counts.values())
    # Largest-remainder method, deterministic tie-break by split order.
    order = sorted(names, key=lambda k: (-(raw[k] - counts[k]), names.index(k)))
    for k in order[:remainder]:
        counts[k] += 1
    # Keep non-empty val/test when feasible.
    if n >= len(names):
        for k in names:
            if counts[k] == 0:
                donor = max(names, key=lambda x: counts[x])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[k] = 1
    return counts


def split_groups_stratified(records: list[ImageRecord], ratios: dict[str, float], seed: int) -> None:
    by_class_sha: dict[str, dict[str, list[ImageRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        by_class_sha[rec.class_name][rec.source_sha256].append(rec)
    rng = random.Random(seed)
    for class_name, groups_by_sha in by_class_sha.items():
        groups = list(groups_by_sha.values())
        groups.sort(key=lambda g: min(r.original_relative_path for r in g))
        rng.shuffle(groups)
        # Allocate by image count rather than by duplicate-group count. Groups
        # remain indivisible, so exact ratios can differ by at most the size of
        # a duplicate group, but large groups do not systematically skew a
        # split merely because they count as one allocation unit.
        targets = allocate_counts(sum(len(group) for group in groups), ratios)
        remaining = dict(targets)
        split_order = list(ratios)
        assigned = {name: 0 for name in split_order}
        for group_index, group in enumerate(groups):
            group_size = len(group)
            empty_splits = [name for name in split_order if assigned[name] == 0]
            groups_left = len(groups) - group_index
            candidates = empty_splits if empty_splits and len(empty_splits) >= groups_left else split_order
            split_name = max(
                candidates,
                key=lambda name: (
                    remaining[name] >= group_size,
                    remaining[name],
                    -split_order.index(name),
                ),
            )
            for rec in group:
                rec.split = split_name
            assigned[split_name] += group_size
            remaining[split_name] -= group_size


def fixed_count_split_by_class(records: list[ImageRecord], per_split: dict[str, int], seed: int) -> None:
    rng = random.Random(seed)
    by_class: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_class[rec.class_name].append(rec)
    for class_name, items in by_class.items():
        items.sort(key=lambda r: r.original_relative_path)
        rng.shuffle(items)
        need = sum(per_split.values())
        if len(items) < need:
            raise RuntimeError(f"Class {class_name} has {len(items)} items, need {need}")
        cursor = 0
        for split_name, count in per_split.items():
            for rec in items[cursor : cursor + count]:
                rec.split = split_name
            cursor += count


def validate_duplicates(records: list[ImageRecord]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_sha[rec.source_sha256].append(rec)
    duplicates = []
    conflicts = []
    for sha, group in sorted(by_sha.items()):
        if len(group) <= 1:
            continue
        classes = sorted({r.class_name for r in group})
        entry = {
            "source_sha256": sha,
            "count": len(group),
            "classes": classes,
            "paths": [r.original_relative_path for r in sorted(group, key=lambda r: r.original_relative_path)],
        }
        if len(classes) > 1:
            conflicts.append(entry)
        else:
            duplicates.append(entry)
    return duplicates, conflicts


def duplicate_report_rows(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten duplicate-group diagnostics into a stable CSV representation."""
    return [
        {
            "source_sha256": group["source_sha256"],
            "count": group["count"],
            "classes": "|".join(group.get("classes", [])),
            "paths": "|".join(group.get("paths", [])),
        }
        for group in groups
    ]


def deduplicate_records(
    records: list[ImageRecord],
) -> tuple[list[ImageRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate before splitting without guessing labels.

    A lexicographically first representative is retained for same-label groups.
    Every member of a cross-label hash group is excluded.
    """
    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_sha[rec.source_sha256].append(rec)
    kept: list[ImageRecord] = []
    excluded_duplicates: list[dict[str, Any]] = []
    excluded_conflicts: list[dict[str, Any]] = []
    for sha, group in sorted(by_sha.items()):
        ordered = sorted(group, key=lambda rec: rec.original_relative_path)
        classes = sorted({rec.class_name for rec in ordered})
        if len(classes) > 1:
            for rec in ordered:
                excluded_conflicts.append(
                    {
                        "source_relative_path": rec.original_relative_path,
                        "original_class": rec.class_name,
                        "source_sha256": sha,
                        "exclusion_reason": "cross_label_exact_duplicate_group",
                    }
                )
            continue
        kept.append(ordered[0])
        for rec in ordered[1:]:
            excluded_duplicates.append(
                {
                    "source_relative_path": rec.original_relative_path,
                    "original_class": rec.class_name,
                    "source_sha256": sha,
                    "exclusion_reason": "same_label_exact_duplicate_non_representative",
                    "retained_relative_path": ordered[0].original_relative_path,
                }
            )
    return kept, excluded_duplicates, excluded_conflicts


def processed_target_for(rec: ImageRecord, dataset: str, processed_root: Path) -> Path:
    class_dir = sanitize_component(rec.class_name)
    source_name = rec.source_path.name
    stem = rec.source_path.stem
    suffix = rec.source_path.suffix.lower() or ".jpg"
    if rec.needs_processing and suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        suffix = ".jpg"
    # Prefix a short hash to avoid collisions from merged source trees.
    name = f"{rec.source_sha256[:12]}_{sanitize_component(stem)}{suffix}"
    if not rec.needs_processing:
        name = f"{rec.source_sha256[:12]}_{sanitize_component(source_name)}"
    return processed_root / dataset / rec.split / class_dir / name


def preprocess_image(src: Path, dst: Path, target_size: int, interpolation: Any) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        w, h = img.size
        if (w, h) != (target_size, target_size):
            scale = target_size / min(w, h)
            new_size = (max(target_size, int(round(w * scale))), max(target_size, int(round(h * scale))))
            img = img.resize(new_size, interpolation)
            left = (img.width - target_size) // 2
            top = (img.height - target_size) // 2
            img = img.crop((left, top, left + target_size, top + target_size))
        tmp = dst.parent / f".{dst.name}.tmp{dst.suffix}"
        save_kwargs = {}
        if dst.suffix.lower() in {".jpg", ".jpeg"}:
            save_kwargs.update({"quality": 95, "subsampling": 0})
        img.save(tmp, **save_kwargs)
        os.replace(tmp, dst)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    if mode == "copy":
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    elif mode == "hardlink":
        os.link(src, tmp)
        os.replace(tmp, dst)
    elif mode == "symlink":
        os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), tmp)
        os.replace(tmp, dst)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def materialize_records(records: list[ImageRecord], dataset: str, args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> None:
    processed_root = root / args.processed_root
    image_cfg = cfg["image_preprocessing"]
    target_size = int(args.image_size or image_cfg["target_size"])
    interpolation = Image.Resampling.BILINEAR
    def materialize_one(rec: ImageRecord) -> None:
        dst = processed_target_for(rec, dataset, processed_root)
        rec.processed_relative_path = rel(dst, root)
        if args.dry_run:
            return
        if dst.exists():
            rec.processed_sha256 = sha256_file(dst)
            return
        if rec.needs_processing:
            preprocess_image(rec.source_path, dst, target_size, interpolation)
        else:
            link_or_copy(rec.source_path, dst, args.link_mode)
        out_hash = sha256_file(dst)
        if out_hash != rec.source_sha256:
            rec.processed_sha256 = out_hash

    if args.dry_run or args.prep_workers <= 1:
        for record in records:
            materialize_one(record)
        return
    with ThreadPoolExecutor(max_workers=args.prep_workers) as executor:
        list(executor.map(materialize_one, records, chunksize=16))


def write_common_outputs(result: DatasetResult, args: argparse.Namespace, root: Path) -> None:
    split_dir = root / args.splits_root / result.dataset
    manifest_rows = []
    for rec in sorted(result.records, key=lambda r: (r.split, r.class_index, r.original_relative_path)):
        manifest_rows.append(
            {
                "original_relative_path": rec.original_relative_path,
                "processed_relative_path": rec.processed_relative_path,
                "class_name": rec.class_name,
                "class_index": rec.class_index,
                "split": rec.split,
                "source_sha256": rec.source_sha256,
                "processed_sha256": rec.processed_sha256,
            }
        )
    write_csv(
        split_dir / "split_manifest.csv",
        manifest_rows,
        [
            "original_relative_path",
            "processed_relative_path",
            "class_name",
            "class_index",
            "split",
            "source_sha256",
            "processed_sha256",
        ],
        args.dry_run,
    )
    summary_rows = []
    counts = Counter((r.split, r.class_name, r.class_index) for r in result.records)
    for (split, cls, idx), count in sorted(counts.items(), key=lambda x: (x[0][0], x[0][2])):
        summary_rows.append({"split": split, "class_name": cls, "class_index": idx, "count": count})
    write_csv(split_dir / "split_summary.csv", summary_rows, ["split", "class_name", "class_index", "count"], args.dry_run)
    write_json(split_dir / "class_to_idx.json", result.class_to_idx, args.dry_run)
    split_config = dict(result.split_config)
    split_config.update(
        {
            "dataset": result.dataset,
            "split_seed": args.split_seed,
            "dry_run": args.dry_run,
            "link_mode": args.link_mode,
            "records": len(result.records),
            "warnings": result.warnings,
        }
    )
    write_json(split_dir / "split_config.json", split_config, args.dry_run)
    write_json(split_dir / "corrupt_images.json", result.corrupt, args.dry_run)
    write_json(split_dir / "duplicates.json", result.duplicate_groups, args.dry_run)
    write_json(split_dir / "label_conflicts.json", result.label_conflicts, args.dry_run)


def create_archive(dataset: str, args: argparse.Namespace, root: Path) -> None:
    if not args.create_archive or args.dry_run:
        return
    source = root / args.processed_root / dataset
    if not source.exists():
        raise RuntimeError(f"Cannot archive missing processed dataset: {source}")
    archive = root / args.archives_root / f"{dataset}.tar"
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".tar.tmp")
    with tarfile.open(tmp, "w") as tar:
        tar.add(source, arcname=dataset)
    os.replace(tmp, archive)


def dataset_raw_path(spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> Path:
    configured = Path(spec["raw_path"])
    configured_data_root = Path(cfg.get("data_root", "data"))
    override_data_root = Path(args.data_root)
    if override_data_root != configured_data_root:
        # Preserve configured dataset folder names while allowing a portable data root override.
        try:
            suffix = configured.relative_to(configured_data_root)
        except ValueError:
            suffix = Path(configured.name)
        return root / override_data_root / suffix
    return root / configured


def collect_folder_records(dataset: str, raw_root: Path, class_roots: list[tuple[Path, str, str]], class_to_idx: dict[str, int], root: Path, target_size: int, exclude: set[str] | None = None, workers: int = 1) -> tuple[list[ImageRecord], list[dict[str, Any]]]:
    exclude = exclude or set()
    tasks: list[tuple[Path, str, str]] = []
    for base, source_split, class_name_override in class_roots:
        if not base.exists():
            continue
        if class_name_override:
            class_dirs = [(base, class_name_override)]
        else:
            class_dirs = [(p, p.name) for p in sorted(base.iterdir(), key=lambda p: class_sort_key(p.name)) if p.is_dir()]
        for class_dir, observed_class in class_dirs:
            class_name = observed_class
            if class_name in exclude:
                continue
            if class_name not in class_to_idx:
                continue
            for path in iter_image_files(class_dir):
                tasks.append((path, source_split, class_name))

    def inspect(task: tuple[Path, str, str]) -> tuple[ImageRecord | None, dict[str, Any] | None]:
        path, source_split, class_name = task
        ok, mode, size, err = image_info(path)
        source_rel = rel(path, root)
        if not ok:
            return None, {"path": source_rel, "class_name": class_name, "error": err}
        rec = ImageRecord(
            source_path=path,
            original_relative_path=source_rel,
            class_name=class_name,
            class_index=class_to_idx[class_name],
            source_sha256=sha256_file(path),
            original_mode=mode,
            original_size=size,
            source_split=source_split,
        )
        rec.needs_processing = not (mode == "RGB" and size == (target_size, target_size))
        return rec, None

    if workers <= 1:
        inspected = map(inspect, tasks)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        inspected = executor.map(inspect, tasks, chunksize=16)
    records: list[ImageRecord] = []
    corrupt: list[dict[str, Any]] = []
    try:
        for record, error in inspected:
            if record is not None:
                records.append(record)
            if error is not None:
                corrupt.append(error)
    finally:
        if workers > 1:
            executor.shutdown(wait=True)
    return records, corrupt


def prepare_folder_custom(dataset: str, spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> DatasetResult:
    raw_root = dataset_raw_path(spec, args, cfg, root)
    if spec.get("source_subdir"):
        candidate = raw_root / spec["source_subdir"]
        if candidate.exists():
            raw_root = candidate
    result = DatasetResult(dataset=dataset, ok=False, dry_run=args.dry_run)
    target_size = int(args.image_size or cfg["image_preprocessing"]["target_size"])
    if not raw_root.exists():
        result.errors.append(f"Raw path does not exist: {rel(raw_root, root)}")
        return result
    exclude = set(spec.get("exclude_class_names", []))
    classes = [p.name for p in raw_root.iterdir() if p.is_dir() and p.name not in exclude]
    result.class_to_idx = deterministic_class_mapping(classes)
    class_roots = [(raw_root, "merged", "")]
    result.records, result.corrupt = collect_folder_records(dataset, raw_root, class_roots, result.class_to_idx, root, target_size, exclude, args.prep_workers)
    raw_count = len(result.records)
    result.duplicate_groups, result.label_conflicts = validate_duplicates(result.records)
    result.records, excluded_duplicates, excluded_conflicts = deduplicate_records(result.records)
    split_dir = root / args.splits_root / dataset
    exclusion_fields = ["source_relative_path", "original_class", "source_sha256", "exclusion_reason"]
    write_csv(
        split_dir / "excluded_same_label_duplicates.csv",
        excluded_duplicates,
        exclusion_fields + ["retained_relative_path"],
        args.dry_run,
    )
    write_csv(split_dir / "excluded_conflicts.csv", excluded_conflicts, exclusion_fields, args.dry_run)
    split_groups_stratified(result.records, spec["ratios"], args.split_seed)
    materialize_records(result.records, dataset, args, cfg, root)
    result.split_config = {
        "split_policy": spec["split_policy"],
        "ratios": spec["ratios"],
        "chosen_raw_source": rel(raw_root, root),
        "include_clutter": bool(spec.get("include_clutter", not exclude)),
        "excluded_classes": sorted(exclude),
        "class_decision": spec.get("class_decision", ""),
        "target_size": target_size,
        "interpolation": cfg["image_preprocessing"].get("interpolation"),
        "duplicate_policy": "Same-label groups retain one deterministic representative; every member of a cross-label group is excluded before splitting.",
        "raw_object_image_count": raw_count,
        "excluded_same_label_duplicate_files": len(excluded_duplicates),
        "excluded_cross_label_conflict_files": len(excluded_conflicts),
        "usable_image_count": len(result.records),
    }
    result.ok = True
    write_common_outputs(result, args, root)
    create_archive(dataset, args, root)
    return result


def canonical_google_class(name: str, aliases: dict[str, str]) -> str | None:
    return aliases.get(name.strip())


def prepare_google4(dataset: str, spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> DatasetResult:
    raw_root = dataset_raw_path(spec, args, cfg, root)
    result = DatasetResult(dataset=dataset, ok=False, dry_run=args.dry_run)
    target_size = int(args.image_size or cfg["image_preprocessing"]["target_size"])
    aliases = spec["class_aliases"]
    result.class_to_idx = {c: i for i, c in enumerate(spec["canonical_classes"])}
    records: list[ImageRecord] = []
    corrupt: list[dict[str, Any]] = []
    unknown_dirs = []
    for split_dir in [raw_root / "train", raw_root / "test"]:
        if not split_dir.exists():
            continue
        for cls_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
            canonical = canonical_google_class(cls_dir.name, aliases)
            if canonical is None:
                unknown_dirs.append(rel(cls_dir, root))
                continue
            recs, bad = collect_folder_records(dataset, raw_root, [(cls_dir, split_dir.name, canonical)], result.class_to_idx, root, target_size, workers=args.prep_workers)
            records.extend(recs)
            corrupt.extend(bad)
    if unknown_dirs:
        result.warnings.append(f"Ignored unknown Google-4 class folders: {unknown_dirs}")
    # Optional unlabeled demo images: any image directly under raw_root/test or configured folder without class label.
    demo = raw_root / spec.get("unlabeled_demo_folder", "unlabeled_demo")
    if demo.exists():
        result.warnings.append(f"Unlabeled demo folder found and excluded from quantitative splits: {rel(demo, root)}")
    result.records, result.corrupt = records, corrupt
    raw_count = len(result.records)
    result.duplicate_groups, result.label_conflicts = validate_duplicates(result.records)
    result.records, excluded_duplicates, excluded_conflicts = deduplicate_records(result.records)
    split_dir = root / args.splits_root / dataset
    exclusion_fields = ["source_relative_path", "original_class", "source_sha256", "exclusion_reason"]
    write_csv(
        split_dir / "excluded_same_label_duplicates.csv",
        excluded_duplicates,
        exclusion_fields + ["retained_relative_path"],
        args.dry_run,
    )
    write_csv(split_dir / "excluded_conflicts.csv", excluded_conflicts, exclusion_fields, args.dry_run)
    split_groups_stratified(result.records, spec["ratios"], args.split_seed)
    materialize_records(result.records, dataset, args, cfg, root)
    result.split_config = {
        "split_policy": spec["split_policy"],
        "ratios": spec["ratios"],
        "class_aliases": aliases,
        "top5_policy": "top5 is undefined/NaN for Google-4 because there are only four classes.",
        "target_size": target_size,
        "duplicate_policy": "Same-label groups retain one deterministic representative; every member of a cross-label group is excluded before splitting.",
        "raw_labeled_image_count": raw_count,
        "excluded_same_label_duplicate_files": len(excluded_duplicates),
        "excluded_cross_label_conflict_files": len(excluded_conflicts),
        "usable_image_count": len(result.records),
    }
    result.ok = True
    write_common_outputs(result, args, root)
    create_archive(dataset, args, root)
    return result


def prepare_oxford(dataset: str, spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> DatasetResult:
    raw_root = dataset_raw_path(spec, args, cfg, root)
    result = DatasetResult(dataset=dataset, ok=False, dry_run=args.dry_run)
    target_size = int(args.image_size or cfg["image_preprocessing"]["target_size"])
    train = raw_root / "train"
    val = next((raw_root / n for n in spec.get("validation_folder_aliases", ["val", "valid"]) if (raw_root / n).is_dir()), None)
    test = raw_root / "test"
    if not train.is_dir() or val is None or not test.is_dir():
        result.errors.append("Oxford source must contain train, val/valid, and test folders; no automatic resplit is allowed.")
        return result
    split_dirs = {"train": train, "val": val, "test": test}
    per_split_classes = {s: {p.name for p in d.iterdir() if p.is_dir()} for s, d in split_dirs.items()}
    if len({tuple(sorted(v, key=class_sort_key)) for v in per_split_classes.values()}) != 1:
        result.errors.append("Oxford class_to_idx mismatch across train/val/test; preparation stopped.")
        result.split_config = {"split_policy": spec["split_policy"], "class_sets": {k: sorted(v, key=class_sort_key) for k, v in per_split_classes.items()}}
        return result
    result.class_to_idx = deterministic_class_mapping(per_split_classes["train"])
    records: list[ImageRecord] = []
    corrupt: list[dict[str, Any]] = []
    for split_name, split_path in split_dirs.items():
        recs, bad = collect_folder_records(dataset, raw_root, [(split_path, split_name, "")], result.class_to_idx, root, target_size, workers=args.prep_workers)
        for rec in recs:
            rec.split = split_name
        records.extend(recs)
        corrupt.extend(bad)
    result.records, result.corrupt = records, corrupt
    result.duplicate_groups, result.label_conflicts = validate_duplicates(result.records)
    by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in result.records:
        by_sha[rec.source_sha256].append(rec)
    excluded_cross_split: list[dict[str, Any]] = []
    conflict_exclusions: list[dict[str, Any]] = []
    keep_ids = {id(rec) for rec in result.records}
    priority = {"train": 0, "val": 1, "test": 2}
    for sha, group in sorted(by_sha.items()):
        if len(group) <= 1:
            continue
        classes = {rec.class_name for rec in group}
        if len(classes) > 1:
            for rec in group:
                keep_ids.discard(id(rec))
                conflict_exclusions.append(
                    {
                        "source_relative_path": rec.original_relative_path,
                        "original_class": rec.class_name,
                        "source_sha256": sha,
                        "exclusion_reason": "cross_label_exact_duplicate_group",
                    }
                )
            continue
        if len({rec.split for rec in group}) > 1:
            retained_split = max((rec.split for rec in group), key=lambda split: priority[split])
            for rec in group:
                if rec.split != retained_split:
                    keep_ids.discard(id(rec))
                    excluded_cross_split.append(
                        {
                            "source_relative_path": rec.original_relative_path,
                            "class_name": rec.class_name,
                            "source_sha256": sha,
                            "original_split": rec.split,
                            "retained_split": retained_split,
                            "exclusion_reason": "same_label_cross_split_duplicate_lower_priority",
                        }
                    )
    result.records = [rec for rec in result.records if id(rec) in keep_ids]
    split_dir = root / args.splits_root / dataset
    write_csv(
        split_dir / "excluded_cross_split_duplicates.csv",
        excluded_cross_split,
        ["source_relative_path", "class_name", "source_sha256", "original_split", "retained_split", "exclusion_reason"],
        args.dry_run,
    )
    write_csv(
        split_dir / "excluded_conflicts.csv",
        conflict_exclusions,
        ["source_relative_path", "original_class", "source_sha256", "exclusion_reason"],
        args.dry_run,
    )
    if conflict_exclusions:
        result.errors.append("Cross-label exact duplicates found; all conflicting copies were excluded and final Oxford preparation is blocked for manual review.")
        result.split_config = {"split_policy": spec["split_policy"], "status": "blocked_cross_label_conflict"}
        write_common_outputs(result, args, root)
        return result
    expected = spec.get("expected_counts", {})
    actual = Counter(r.split for r in result.records)
    for split_name, expected_count in expected.items():
        if actual.get(split_name, 0) != expected_count:
            result.warnings.append(f"Oxford {split_name} count is {actual.get(split_name, 0)}, expected {expected_count}; preserved existing split without resplitting.")
    materialize_records(result.records, dataset, args, cfg, root)
    result.split_config = {
        "split_policy": spec["split_policy"],
        "source_validation_folder": val.name,
        "expected_counts": expected,
        "actual_counts": dict(actual),
        "source_counts_before_exclusion": {split: sum(rec.source_split == split for rec in records) for split in SPLITS},
        "excluded_cross_split_duplicate_files": len(excluded_cross_split),
        "test_was_resplit": False,
        "target_size": target_size,
    }
    result.ok = True
    write_common_outputs(result, args, root)
    create_archive(dataset, args, root)
    return result


def extract_mat_strings(obj: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(obj, str):
        return [obj]
    arr = np.asarray(obj)
    if arr.dtype.kind in {"U", "S"}:
        return [str(x).strip() for x in arr.ravel() if str(x).strip()]
    if arr.dtype == object:
        for x in arr.ravel():
            strings.extend(extract_mat_strings(x))
    return strings


def load_stanford_metadata(raw_root: Path, spec: dict[str, Any]) -> tuple[list[tuple[str, int]], list[tuple[str, int]], str]:
    """Load only lightweight Stanford Dogs metadata fields, never image matrices."""
    if loadmat is None:
        return [], [], "scipy.io.loadmat is unavailable"
    found: dict[str, list[tuple[str, int]]] = {}
    used = []
    for split in ["train", "test"]:
        entries: list[tuple[str, int]] = []
        var_name = f"{split}_info"
        for name in spec["metadata_candidates"][split]:
            path = raw_root / name
            if not path.exists():
                continue
            try:
                data = loadmat(path, variable_names=[var_name], squeeze_me=True, struct_as_record=False)
                info = data.get(var_name)
                if info is not None and hasattr(info, "file_list"):
                    values = np.asarray(getattr(info, "file_list")).ravel()
                    labels = np.asarray(getattr(info, "labels")).ravel()
                    entries = [
                        (str(ref).strip().replace("\\", "/"), int(label))
                        for ref, label in zip(values, labels, strict=True)
                        if str(ref).strip()
                    ]
                elif info is not None:
                    entries = [(value, -1) for value in extract_mat_strings(info)]
                used.append(f"{name}:{var_name}")
                break
            except Exception as exc:
                return [], [], f"Could not read {path.name}:{var_name}: {type(exc).__name__}: {exc}"
        found[split] = [(ref, label) for ref, label in entries if any(ref.lower().endswith(ext) for ext in IMAGE_EXTENSIONS)]
    return found.get("train", []), found.get("test", []), ",".join(used) if used else "no metadata files found"


def resolve_stanford_path(raw_root: Path, ref: str) -> Path | None:
    candidates = [raw_root / ref, raw_root / "Images" / ref, raw_root / "images" / ref]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    basename = Path(ref).name
    for c in raw_root.rglob(basename):
        if c.is_file():
            return c
    return None


def prepare_stanford(dataset: str, spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> DatasetResult:
    raw_root = dataset_raw_path(spec, args, cfg, root)
    result = DatasetResult(dataset=dataset, ok=False, dry_run=args.dry_run)
    target_size = int(args.image_size or cfg["image_preprocessing"]["target_size"])
    train_entries, test_entries, meta_reason = load_stanford_metadata(raw_root, spec)
    records: list[ImageRecord] = []
    fallback_reason = ""
    if train_entries and test_entries:
        train_refs = [ref for ref, _ in train_entries]
        test_refs = [ref for ref, _ in test_entries]
        missing = [ref for ref in train_refs + test_refs if resolve_stanford_path(raw_root, ref) is None]
        if not missing:
            all_entries = [(ref, label, "official_train") for ref, label in train_entries] + [(ref, label, "test") for ref, label in test_entries]
            class_names = sorted({Path(ref).parent.name for ref, _, _ in all_entries}, key=class_sort_key)
            result.class_to_idx = deterministic_class_mapping(class_names)
            label_to_class: dict[int, str] = {}
            inconsistent_labels: list[dict[str, Any]] = []
            for ref, label, source_split in all_entries:
                cls = Path(ref).parent.name
                previous = label_to_class.setdefault(label, cls)
                if previous != cls:
                    inconsistent_labels.append({"reference": ref, "label": label, "expected_class": previous, "observed_class": cls, "source_split": source_split})
                if label < 1 or label > len(class_names) or result.class_to_idx[cls] != label - 1:
                    inconsistent_labels.append(
                        {
                            "reference": ref,
                            "label": label,
                            "expected_zero_based_index": result.class_to_idx[cls],
                            "observed_class": cls,
                            "source_split": source_split,
                        }
                    )
            duplicate_train_refs = len(train_refs) - len(set(train_refs))
            duplicate_test_refs = len(test_refs) - len(set(test_refs))
            reference_overlap = sorted(set(train_refs) & set(test_refs))
            if inconsistent_labels or duplicate_train_refs or duplicate_test_refs or reference_overlap:
                result.errors.append("Stanford metadata is internally inconsistent; official preparation is blocked.")
                result.split_config = {
                    "split_source": "blocked_official_metadata_inconsistent",
                    "inconsistent_label_examples": inconsistent_labels[:20],
                    "duplicate_train_references": duplicate_train_refs,
                    "duplicate_test_references": duplicate_test_refs,
                    "official_reference_overlap": reference_overlap[:20],
                }
                write_common_outputs(result, args, root)
                return result
            def inspect_official_entry(entry: tuple[str, int, str]) -> tuple[ImageRecord | None, dict[str, Any] | None]:
                ref, _label, source_split = entry
                path = resolve_stanford_path(raw_root, ref)
                if path is None:
                    return None, {"path": ref, "error": "metadata reference not found"}
                cls = Path(ref).parent.name
                ok, mode, size, err = image_info(path)
                if not ok:
                    return None, {"path": rel(path, root), "class_name": cls, "error": err}
                rec = ImageRecord(path, rel(path, root), cls, result.class_to_idx[cls], source_sha256=sha256_file(path), original_mode=mode, original_size=size, source_split=source_split)
                rec.needs_processing = not (mode == "RGB" and size == (target_size, target_size))
                return rec, None

            corrupt = []
            with ThreadPoolExecutor(max_workers=max(1, args.prep_workers)) as executor:
                for record, error in executor.map(inspect_official_entry, all_entries, chunksize=32):
                    if record is not None:
                        records.append(record)
                    if error is not None:
                        corrupt.append(error)
            result.corrupt = corrupt
            if corrupt:
                result.errors.append(f"Stanford official split contains {len(corrupt)} unreadable images; preparation is blocked.")
                result.split_config = {
                    "split_source": "blocked_official_images_unreadable",
                    "metadata_source": meta_reason,
                    "unreadable_images": len(corrupt),
                }
                write_common_outputs(result, args, root)
                return result
            # Split official train only; official test untouched.
            official_train = [r for r in records if r.source_split == "official_train"]
            fixed = [r for r in records if r.source_split == "test"]
            split_groups_stratified(official_train, spec["official_train_val_ratios"], args.split_seed)
            official_train_by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
            for record in official_train:
                official_train_by_sha[record.source_sha256].append(record)
            reconciled_hash_groups = 0
            for group in official_train_by_sha.values():
                if len({record.split for record in group}) > 1:
                    retained_split = "train" if any(record.split == "train" for record in group) else "val"
                    for record in group:
                        record.split = retained_split
                    reconciled_hash_groups += 1
            for r in fixed:
                r.split = "test"
            result.records = records
            result.split_config = {
                "split_source": "official",
                "metadata_source": meta_reason,
                "official_train_references": len(train_refs),
                "official_test_references": len(test_refs),
                "missing_references": 0,
                "duplicate_metadata_entries": 0,
                "official_train_test_reference_overlap": 0,
                "official_train_val_ratios": spec["official_train_val_ratios"],
                "official_train_hash_groups_reconciled_across_labels": reconciled_hash_groups,
                "official_test_preserved_unchanged": True,
                "target_size": target_size,
            }
        else:
            fallback_reason = f"Official metadata exists but image references could not be mapped, examples: {missing[:5]}"
    else:
        fallback_reason = f"Official metadata unavailable or contains no image references: {meta_reason}"
    if not records:
        result.errors.append(fallback_reason + "; automatic fallback is disabled for this preparation run.")
        result.split_config = {
            "split_source": "blocked_official_metadata_unmatched",
            "fallback_reason": fallback_reason,
            "automatic_fallback_used": False,
        }
        write_common_outputs(result, args, root)
        return result
    result.duplicate_groups, result.label_conflicts = validate_duplicates(result.records)
    if result.split_config.get("split_source") == "official":
        result.split_config["exact_duplicate_policy"] = (
            "Diagnostic only for anomalies already present in the official Stanford Dogs benchmark; "
            "official test references and labels are preserved unchanged."
        )
        result.split_config["same_label_duplicate_groups"] = len(result.duplicate_groups)
        result.split_config["cross_label_identical_image_groups"] = len(result.label_conflicts)
        split_dir = root / args.splits_root / dataset
        write_csv(
            split_dir / "same_label_duplicates.csv",
            duplicate_report_rows(result.duplicate_groups),
            ["source_sha256", "count", "classes", "paths"],
            args.dry_run,
        )
        write_csv(
            split_dir / "cross_label_identical_images.csv",
            duplicate_report_rows(result.label_conflicts),
            ["source_sha256", "count", "classes", "paths"],
            args.dry_run,
        )
    elif result.label_conflicts:
        result.errors.append("Cross-label exact duplicates found in fallback data; preparation is blocked.")
        result.split_config["status"] = "blocked_label_conflict"
        write_common_outputs(result, args, root)
        return result
    materialize_records(result.records, dataset, args, cfg, root)
    result.ok = True
    write_common_outputs(result, args, root)
    create_archive(dataset, args, root)
    return result


def cifar_image_hashes(data: Any) -> list[str]:
    arr = np.asarray(data, dtype=np.uint8)
    if arr.ndim == 4:
        flat = arr.reshape(arr.shape[0], -1)
    else:
        flat = arr.reshape(arr.shape[0], -1)
    return [hashlib.sha256(np.ascontiguousarray(flat[i]).tobytes()).hexdigest() for i in range(flat.shape[0])]


def split_cifar_indices(labels: np.ndarray, train_per_class: int, val_per_class: int, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for cls in sorted(set(int(x) for x in labels.tolist())):
        idxs = [int(i) for i in np.flatnonzero(labels == cls)]
        rng.shuffle(idxs)
        train_cls = idxs[:train_per_class]
        val_cls = idxs[train_per_class : train_per_class + val_per_class]
        train_indices.extend(sorted(train_cls))
        val_indices.extend(sorted(val_cls))
    return sorted(train_indices), sorted(val_indices)


def materialize_cifar_compat(raw_root: Path, args: argparse.Namespace, root: Path) -> str:
    target = root / args.processed_root / "cifar100" / "cifar-100-python"
    if args.dry_run:
        return rel(target, root)
    target.mkdir(parents=True, exist_ok=True)
    for name in ["train", "test", "meta", "file.txt"]:
        src = raw_root / name
        if src.exists():
            link_or_copy(src, target / name, args.link_mode)
    return rel(target, root)


def load_cifar_batch(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def prepare_cifar100(dataset: str, spec: dict[str, Any], args: argparse.Namespace, cfg: dict[str, Any], root: Path) -> DatasetResult:
    raw_root = dataset_raw_path(spec, args, cfg, root)
    result = DatasetResult(dataset=dataset, ok=False, dry_run=args.dry_run)
    train_file, test_file, meta_file = raw_root / "train", raw_root / "test", raw_root / "meta"
    if not train_file.exists() or not test_file.exists() or not meta_file.exists():
        result.errors.append(f"CIFAR-100 pickle files train/test/meta not found under {rel(raw_root, root)}")
        return result
    train = load_cifar_batch(train_file)
    test = load_cifar_batch(test_file)
    meta = load_cifar_batch(meta_file)
    train_data = train.get("data") if "data" in train else train.get(b"data")
    test_data = test.get("data") if "data" in test else test.get(b"data")
    labels = np.asarray(train.get("fine_labels") or train.get(b"fine_labels"), dtype=np.int64)
    test_labels = np.asarray(test.get("fine_labels") or test.get(b"fine_labels"), dtype=np.int64)
    names = meta.get("fine_label_names") or meta.get(b"fine_label_names")
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]
    if len(labels) != 50000 or len(test_labels) != 10000:
        result.warnings.append(f"CIFAR counts differ from official expectation: train={len(labels)}, test={len(test_labels)}")
    result.class_to_idx = {name: i for i, name in enumerate(names)}

    train_hashes = cifar_image_hashes(train_data)
    test_hashes = cifar_image_hashes(test_data)
    all_hash_records: list[tuple[str, int, str, int]] = []
    all_hash_records.extend((h, int(labels[i]), "train", i) for i, h in enumerate(train_hashes))
    all_hash_records.extend((h, int(test_labels[i]), "test", i) for i, h in enumerate(test_hashes))
    # Pseudo-records cover all official CIFAR images. They are useful even if
    # duplicate label conflicts block split materialization.
    result.records = []
    for i in range(len(labels)):
        cls_idx = int(labels[i])
        result.records.append(
            ImageRecord(
                train_file,
                f"data/cifar100/train:{i}",
                names[cls_idx],
                cls_idx,
                split="official_train_unassigned",
                source_sha256=train_hashes[i],
                processed_relative_path=f"data/processed/cifar100/cifar-100-python/train:{i}",
            )
        )
    for i in range(len(test_labels)):
        cls_idx = int(test_labels[i])
        result.records.append(
            ImageRecord(
                test_file,
                f"data/cifar100/test:{i}",
                names[cls_idx],
                cls_idx,
                split="test",
                source_sha256=test_hashes[i],
                processed_relative_path=f"data/processed/cifar100/cifar-100-python/test:{i}",
            )
        )
    by_sha: dict[str, list[tuple[str, int, str, int]]] = defaultdict(list)
    for item in all_hash_records:
        by_sha[item[0]].append(item)
    for sha, group in sorted(by_sha.items()):
        if len(group) <= 1:
            continue
        classes = sorted({names[item[1]] for item in group})
        entry = {
            "source_sha256": sha,
            "count": len(group),
            "classes": classes,
            "paths": [f"data/cifar100/{part}:{idx}" for _, _, part, idx in group],
        }
        if len(classes) > 1:
            result.label_conflicts.append(entry)
        else:
            result.duplicate_groups.append(entry)
    all_duplicate_groups = result.duplicate_groups + result.label_conflicts
    cross_official_duplicates = [
        entry
        for entry in all_duplicate_groups
        if any("/train:" in path for path in entry["paths"]) and any("/test:" in path for path in entry["paths"])
    ]
    split_dir = root / args.splits_root / dataset
    write_csv(
        split_dir / "same_label_duplicates.csv",
        duplicate_report_rows(result.duplicate_groups),
        ["source_sha256", "count", "classes", "paths"],
        args.dry_run,
    )
    write_csv(
        split_dir / "cross_label_identical_images.csv",
        duplicate_report_rows(result.label_conflicts),
        ["source_sha256", "count", "classes", "paths"],
        args.dry_run,
    )
    write_csv(
        split_dir / "official_train_test_duplicates.csv",
        duplicate_report_rows(cross_official_duplicates),
        ["source_sha256", "count", "classes", "paths"],
        args.dry_run,
    )

    train_indices, val_indices = split_cifar_indices(labels, spec["train_per_class"], spec["val_per_class"], args.split_seed)
    if set(train_indices) & set(val_indices):
        raise RuntimeError("CIFAR train/validation indices overlap")
    compat_dir = materialize_cifar_compat(raw_root, args, root)
    result.records = []
    split_by_train_idx = {i: "train" for i in train_indices}
    split_by_train_idx.update({i: "val" for i in val_indices})
    for i in range(len(labels)):
        cls_idx = int(labels[i])
        split = split_by_train_idx[i]
        result.records.append(
            ImageRecord(
                train_file,
                f"data/cifar100/train:{i}",
                names[cls_idx],
                cls_idx,
                split=split,
                source_sha256=train_hashes[i],
                processed_relative_path=f"{compat_dir}/train:{i}",
            )
        )
    for i in range(len(test_labels)):
        cls_idx = int(test_labels[i])
        result.records.append(
            ImageRecord(
                test_file,
                f"data/cifar100/test:{i}",
                names[cls_idx],
                cls_idx,
                split="test",
                source_sha256=test_hashes[i],
                processed_relative_path=f"{compat_dir}/test:{i}",
            )
        )
    result.split_config = {
        "split_policy": spec["split_policy"],
        "split_seed": args.split_seed,
        "official_train_count": int(len(labels)),
        "official_test_count": int(len(test_labels)),
        "train_count": len(train_indices),
        "val_count": len(val_indices),
        "test_count": int(len(test_labels)),
        "test_policy": "Official CIFAR-100 test pickle is untouched and is never used for validation/checkpoint selection.",
        "torchvision_root": str(Path(compat_dir).parent),
        "compatibility_copy": compat_dir,
        "official_test_preserved_unchanged": True,
        "duplicate_policy": "Diagnostic only. Official CIFAR samples, labels, and official train/test membership are never changed because of exact-image anomalies.",
        "duplicate_anomalies_used_to_modify_benchmark": False,
        "same_label_duplicate_groups": len(result.duplicate_groups),
        "cross_label_identical_image_groups": len(result.label_conflicts),
        "official_train_test_duplicate_groups": len(cross_official_duplicates),
    }
    if not args.dry_run:
        split_dir.mkdir(parents=True, exist_ok=True)
        np.save(split_dir / "train_indices.npy", np.asarray(train_indices, dtype=np.int64))
        np.save(split_dir / "val_indices.npy", np.asarray(val_indices, dtype=np.int64))
    result.ok = True
    write_common_outputs(result, args, root)
    return result


def summarize_result(result: DatasetResult) -> str:
    counts = Counter(r.split for r in result.records)
    class_count = len(result.class_to_idx)
    status = "OK" if result.ok else "FAILED"
    parts = [f"{result.dataset}: {status}; classes={class_count}; records={len(result.records)}; splits={dict(counts)}"]
    if result.corrupt:
        parts.append(f"corrupt={len(result.corrupt)}")
    if result.duplicate_groups:
        parts.append(f"duplicate_sha_groups={len(result.duplicate_groups)}")
    if result.label_conflicts:
        parts.append(f"label_conflicts={len(result.label_conflicts)}")
    if result.warnings:
        parts.append("warnings=" + " | ".join(result.warnings[:5]))
    if result.errors:
        parts.append("errors=" + " | ".join(result.errors[:5]))
    return "; ".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare deterministic dataset splits and processed image folders.")
    p.add_argument("--dataset", nargs="+", default=["all"], help="Dataset(s): all, cifar100, caltech256, google4, oxford102, stanford120")
    p.add_argument("--config", default=str(CONFIG_PATH), help="JSON-compatible YAML dataset config path")
    p.add_argument("--dry-run", action="store_true", help="Inspect and report without writing processed data or split files")
    p.add_argument("--split-seed", type=int, default=None, help="Split seed, independent of training seeds (default from config: 42)")
    p.add_argument("--data-root", default=None, help="Override data root relative to project root")
    p.add_argument("--processed-root", default=None, help="Processed output root relative to project root")
    p.add_argument("--splits-root", default=None, help="Split metadata root relative to project root")
    p.add_argument("--archives-root", default=None, help="Archive output root relative to project root")
    p.add_argument("--link-mode", choices=["copy", "hardlink", "symlink"], default=None, help="How to materialize already-compatible images")
    p.add_argument("--create-archive", action="store_true", help="Create data/archives/<dataset>.tar after materialization")
    p.add_argument("--image-size", type=int, default=None, help="Override large-image deterministic processed size")
    p.add_argument("--prep-workers", type=int, default=min(8, os.cpu_count() or 1), help="Parallel workers for deterministic image materialization")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()
    cfg = load_config(root / args.config)
    args.split_seed = int(args.split_seed if args.split_seed is not None else cfg.get("default_split_seed", 42))
    args.data_root = args.data_root or cfg.get("data_root", "data")
    args.processed_root = args.processed_root or cfg.get("processed_root", "data/processed")
    args.splits_root = args.splits_root or cfg.get("splits_root", "data/splits")
    args.archives_root = args.archives_root or cfg.get("archives_root", "data/archives")
    args.link_mode = args.link_mode or cfg.get("default_link_mode", "copy")
    specs = cfg["datasets"]
    selected = list(specs) if "all" in args.dataset else args.dataset
    unknown = [d for d in selected if d not in specs]
    if unknown:
        print(f"Unknown dataset(s): {unknown}. Valid: {sorted(specs)}", file=sys.stderr)
        return 2
    print(f"Dataset preparation root: {root}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'WRITE'}; split_seed={args.split_seed}; link_mode={args.link_mode}")
    failures = 0
    for dataset in selected:
        spec = specs[dataset]
        try:
            if dataset == "cifar100":
                result = prepare_cifar100(dataset, spec, args, cfg, root)
            elif dataset == "google4":
                result = prepare_google4(dataset, spec, args, cfg, root)
            elif dataset == "oxford102":
                result = prepare_oxford(dataset, spec, args, cfg, root)
            elif dataset == "stanford120":
                result = prepare_stanford(dataset, spec, args, cfg, root)
            else:
                result = prepare_folder_custom(dataset, spec, args, cfg, root)
        except Exception as exc:
            failures += 1
            print(f"{dataset}: FAILED; {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if not result.ok:
            failures += 1
        print(summarize_result(result))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
