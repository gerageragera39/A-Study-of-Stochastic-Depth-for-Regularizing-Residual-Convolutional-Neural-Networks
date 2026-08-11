#!/usr/bin/env python3
"""Recover runs that finished training but exited before final test evaluation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CONDITIONS = ("no_sd", "sd_per_batch", "sd_per_sample", "dropout")
DATASETS = {
    "cifar100": ("cifar", "resnet110", "cifar_model.train"),
    "caltech256": ("bottleneck", "resnet101", "bottleneck_resnet_model.train"),
    "google4": ("bottleneck", "resnet101", "bottleneck_resnet_model.train"),
    "oxford102": ("bottleneck", "resnet101", "bottleneck_resnet_model.train"),
    "stanford120": ("bottleneck", "resnet101", "bottleneck_resnet_model.train"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run test-only recovery for completed training runs missing DONE/test row.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, action="append")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-root", default=None, help="Persistent or staged processed data root to pass to trainer.")
    parser.add_argument("--precision", default="fp32", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def has_test_row(run_dir: Path) -> bool:
    metrics = run_dir / "metrics.csv"
    if not metrics.exists():
        return False
    try:
        import pandas as pd

        df = pd.read_csv(metrics, usecols=["record_type"])
        return bool((df["record_type"] == "test").any())
    except Exception:
        return False


def discover(args: argparse.Namespace) -> list[Path]:
    pipeline, architecture, _ = DATASETS[args.dataset]
    root = Path(args.results_dir) / pipeline / args.dataset / architecture
    batches = args.batch_size
    if not batches and root.exists():
        batches = sorted(int(path.name.split("_", 1)[1]) for path in root.glob("batch_*") if path.name.split("_", 1)[-1].isdigit())
    conditions = args.conditions or list(CONDITIONS)
    run_dirs = []
    for batch in batches or []:
        for condition in conditions:
            cond_dir = root / f"batch_{batch}" / condition
            seeds = args.seeds
            if not seeds and cond_dir.exists():
                seeds = sorted(int(path.name.split("_", 1)[1]) for path in cond_dir.glob("seed_*") if path.name.split("_", 1)[-1].isdigit())
            for seed in seeds or []:
                run_dir = cond_dir / f"seed_{seed}"
                status = read_json(run_dir / "status.json")
                if (run_dir / "DONE").exists() and has_test_row(run_dir):
                    continue
                if (run_dir / "best_model.pth").exists() and status.get("state") in {"training_complete", "test_complete", "interrupted", "running", "failed", None}:
                    run_dirs.append(run_dir)
    return run_dirs


def parse_run_identity(run_dir: Path) -> tuple[int | None, str | None, int | None]:
    seed = None
    condition = None
    batch_size = None
    for part in run_dir.parts:
        if part.startswith("seed_") and part.split("_", 1)[1].isdigit():
            seed = int(part.split("_", 1)[1])
        if part.startswith("batch_") and part.split("_", 1)[1].isdigit():
            batch_size = int(part.split("_", 1)[1])
        if part in CONDITIONS:
            condition = part
    return seed, condition, batch_size


def module_supports_test_only(module: str) -> bool:
    result = subprocess.run([sys.executable, "-m", module, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return result.returncode == 0 and "--test-only" in result.stdout


def command_for(args: argparse.Namespace, run_dir: Path) -> list[str]:
    _, _, module = DATASETS[args.dataset]
    if not module_supports_test_only(module):
        raise RuntimeError(f"{module} does not expose --test-only; refusing to rerun training for recovery")
    seed, condition, batch_size = parse_run_identity(run_dir)
    cmd = [
        sys.executable,
        "-m",
        module,
        "--dataset",
        args.dataset,
        "--output-dir",
        str(run_dir),
        "--resume",
        "--test-only",
        "--precision",
        args.precision,
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if condition is not None:
        cmd += ["--condition", condition]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    if args.data_root:
        if args.dataset == "cifar100":
            cmd += ["--data-dir", args.data_root]
        else:
            cmd += ["--data-root", args.data_root]
    return cmd


def main() -> int:
    args = parse_args()
    run_dirs = discover(args)
    if not run_dirs:
        print("No missing test evaluations found.")
        return 0
    failures = 0
    for run_dir in run_dirs:
        try:
            cmd = command_for(args, run_dir)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(" ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd)
        if result.returncode != 0:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
