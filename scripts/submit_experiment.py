#!/usr/bin/env python3
"""Submit one-condition, one-seed-per-task SLURM arrays for accuracy runs."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# Make sibling script helpers importable when this file is executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_results import CONDITIONS, DATASETS, validate_done_run  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit stochastic-depth training arrays without combining conditions in a task.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--batch-size", required=True, type=int)
    condition_group = parser.add_mutually_exclusive_group(required=True)
    condition_group.add_argument("--condition", choices=CONDITIONS)
    condition_group.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--precision", default="fp32", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--time", default="20:00:00", help="SLURM wall time. Default is 20:00:00; repository reference scripts do not verify 24h.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--benchmark-epochs", type=int, default=None, help="Run only a technical benchmark prefix; never creates DONE.")
    parser.add_argument("--pL", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-milestones", default=None)
    parser.add_argument("--lr-gamma", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="Defaults to SLURM_CPUS_PER_TASK inside the launcher.")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--active-results-root", default=None, help="Persistent active results root. Defaults to $ACTIVE_RESULTS_ROOT or $HPCVAULT/results.")
    parser.add_argument("--archive-results-root", default="", help="Optional secondary archive results root.")
    parser.add_argument("--data-root", default="", help="Persistent processed data root. If empty, launcher uses $PROJECT_ROOT/data/processed or staged archive.")
    parser.add_argument("--conda-env", default=None, help="Conda environment path. Defaults to $NHR_CONDA_ENV; required for non-dry submit.")
    parser.add_argument("--performance-mode", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--compile", action="store_true", dest="compile_enabled")
    parser.add_argument("--resume", action="store_true", default=True, help="Pass --resume to the trainer (default: enabled).")
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--dry-run", action="store_true", help="Print sbatch commands without submitting.")
    return parser.parse_args()


def active_results_root(args: argparse.Namespace) -> Path:
    if args.active_results_root:
        return Path(args.active_results_root).expanduser()
    if os.environ.get("ACTIVE_RESULTS_ROOT"):
        return Path(os.environ["ACTIVE_RESULTS_ROOT"]).expanduser()
    if os.environ.get("HPCVAULT"):
        return Path(os.environ["HPCVAULT"]).expanduser() / "results"
    if args.dry_run:
        return Path("results")
    raise SystemExit("ERROR: persistent active results root is not set. Use --active-results-root, $ACTIVE_RESULTS_ROOT, or $HPCVAULT.")


def run_dir(results_root: Path, dataset: str, batch_size: int, condition: str, seed: int) -> Path:
    pipeline, architecture, _ = DATASETS[dataset]
    return results_root / pipeline / dataset / architecture / f"batch_{batch_size}" / condition / f"seed_{seed}"


def slurm_script(dataset: str) -> Path:
    pipeline, _, _ = DATASETS[dataset]
    script_name = "cifar_train.slurm" if pipeline == "cifar" else "bottleneck_train.slurm"
    return Path(__file__).resolve().parent / "slurm" / script_name


def build_sbatch_command(args: argparse.Namespace, condition: str, seeds: list[int], results_root: Path, conda_env: str) -> list[str]:
    script = slurm_script(args.dataset)
    job_name = f"{args.dataset}_b{args.batch_size}_{condition}"
    cmd = [
        "sbatch",
        "--parsable",
        f"--chdir={Path(__file__).resolve().parent.parent}",
        f"--job-name={job_name}",
        f"--array=0-{len(seeds) - 1}",
        f"--time={args.time}",
        str(script),
        args.dataset,
        str(args.batch_size),
        condition,
        ",".join(str(seed) for seed in seeds),
        args.precision,
        str(results_root),
        args.archive_results_root or "",
        args.data_root or "",
        conda_env,
        str(args.epochs),
        str(args.pL),
        "" if args.lr is None else str(args.lr),
        "" if args.lr_milestones is None else args.lr_milestones,
        "" if args.lr_gamma is None else str(args.lr_gamma),
        "" if args.num_workers is None else str(args.num_workers),
        str(args.checkpoint_every),
        "1" if args.performance_mode else "0",
        "1" if args.deterministic else "0",
        "1" if args.compile_enabled else "0",
        "1" if args.resume else "0",
        "" if args.benchmark_epochs is None else str(args.benchmark_epochs),
    ]
    return cmd


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("ERROR: --batch-size must be positive.")
    if not args.seeds:
        raise SystemExit("ERROR: --seeds must contain at least one seed.")
    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("ERROR: --seeds contains duplicates.")
    if args.performance_mode and args.deterministic:
        raise SystemExit("ERROR: --performance-mode and --deterministic must not be mixed.")
    conda_env = args.conda_env or os.environ.get("NHR_CONDA_ENV") or ""
    if not conda_env and not args.dry_run:
        raise SystemExit("ERROR: NHR_CONDA_ENV is not set. Pass --conda-env or export NHR_CONDA_ENV before submitting.")
    if shutil.which("sbatch") is None and not args.dry_run:
        raise SystemExit("ERROR: sbatch is not available on PATH. Run this helper on the SLURM login node or use --dry-run.")

    results_root = active_results_root(args)
    (Path(__file__).resolve().parent.parent / "slurm_logs").mkdir(exist_ok=True)
    conditions = list(args.conditions) if args.conditions else [args.condition]
    for condition in conditions:
        runnable_seeds: list[int] = []
        skipped: list[tuple[int, Path]] = []
        for seed in args.seeds:
            path = run_dir(results_root, args.dataset, args.batch_size, condition, seed)
            ok, reason, _ = validate_done_run(path)
            if ok:
                skipped.append((seed, path))
            else:
                runnable_seeds.append(seed)
                if path.exists():
                    print(f"Will submit seed {seed}; existing run is not complete: {reason}")
        print(f"\nCondition: {condition}")
        if skipped:
            print("Skipped valid DONE runs:")
            for seed, path in skipped:
                print(f"  seed {seed}: {path}")
        if not runnable_seeds:
            print("No tasks to submit for this condition.")
            continue
        expected_paths = [run_dir(results_root, args.dataset, args.batch_size, condition, seed) for seed in runnable_seeds]
        print("Expected output paths:")
        for path in expected_paths:
            print(f"  {path}")
        cmd = build_sbatch_command(args, condition, runnable_seeds, results_root, conda_env)
        printable = " ".join(shlex.quote(part) for part in cmd)
        if args.dry_run:
            print(f"DRY RUN: {printable}")
            continue
        result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(f"Submitted job ID: {result.stdout.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
