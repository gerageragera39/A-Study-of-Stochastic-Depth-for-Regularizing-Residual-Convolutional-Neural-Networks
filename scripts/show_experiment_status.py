#!/usr/bin/env python3
"""Show grouped status for stochastic-depth experiment runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CONDITIONS = ("no_sd", "sd_per_batch", "sd_per_sample", "dropout")
DATASETS = {
    "cifar100": ("cifar", "resnet110", 110),
    "caltech256": ("bottleneck", "resnet101", 101),
    "google4": ("bottleneck", "resnet101", 101),
    "oxford102": ("bottleneck", "resnet101", 101),
    "stanford120": ("bottleneck", "resnet101", 101),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show experiment status grouped by batch size, condition, and seed.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, action="append")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def discover(args: argparse.Namespace) -> list[dict]:
    pipeline, architecture, depth = DATASETS[args.dataset]
    root = Path(args.results_dir) / pipeline / args.dataset / architecture
    batches = args.batch_size
    if not batches and root.exists():
        batches = sorted(int(path.name.split("_", 1)[1]) for path in root.glob("batch_*") if path.name.split("_", 1)[-1].isdigit())
    batches = batches or []
    conditions = args.conditions or list(CONDITIONS)
    rows = []
    for batch in batches:
        for condition in conditions:
            cond_dir = root / f"batch_{batch}" / condition
            seeds = args.seeds
            if not seeds and cond_dir.exists():
                seeds = sorted(int(path.name.split("_", 1)[1]) for path in cond_dir.glob("seed_*") if path.name.split("_", 1)[-1].isdigit())
            for seed in seeds or []:
                run_dir = cond_dir / f"seed_{seed}"
                status = read_json(run_dir / "status.json")
                done = (run_dir / "DONE").exists()
                rows.append(
                    {
                        "batch_size": batch,
                        "condition": condition,
                        "seed": seed,
                        "state": status.get("state", "missing" if not run_dir.exists() else "unknown"),
                        "epoch": status.get("current_epoch", status.get("epoch", "")),
                        "total_epochs": status.get("total_epochs", ""),
                        "global_step": status.get("global_step", ""),
                        "best_epoch": status.get("best_epoch", ""),
                        "best_val_top1": status.get("best_val_top1", status.get("best_validation_metrics", {}).get("top1", status.get("best_validation_metrics", {}).get("val_top1", ""))),
                        "test_completed": status.get("test_complete", status.get("test_completed", done)),
                        "done": done,
                        "reason": status.get("interruption_reason") or status.get("error_message") or "",
                        "run_dir": str(run_dir),
                    }
                )
    return rows


def main() -> int:
    args = parse_args()
    rows = discover(args)
    if not rows:
        print(f"No runs found for dataset={args.dataset} under {args.results_dir}")
        return 0
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["batch_size"], row["condition"])].append(row)
    for (batch, condition), items in sorted(grouped.items()):
        print(f"\nBatch {batch} | {condition}")
        print("seed       state              epoch       step        best_epoch  best_val_top1  test  done  reason")
        print("-" * 110)
        for row in sorted(items, key=lambda item: item["seed"]):
            epoch_text = f"{row['epoch']}/{row['total_epochs']}" if row["total_epochs"] != "" else str(row["epoch"])
            print(
                f"{row['seed']:<10} {str(row['state']):<18} {epoch_text:<11} {str(row['global_step']):<11} "
                f"{str(row['best_epoch']):<11} {str(row['best_val_top1']):<14} {str(row['test_completed']):<5} {str(row['done']):<5} {row['reason']}"
            )
    complete = sum(1 for row in rows if row["done"])
    print(f"\nDONE: {complete}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
