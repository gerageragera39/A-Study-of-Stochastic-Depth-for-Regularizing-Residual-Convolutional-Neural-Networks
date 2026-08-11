"""Run the complete CIFAR-100 stochastic-depth comparison.

A single invocation trains and evaluates all three experimental conditions for
each seed:

1. ResNet baseline without stochastic depth.
2. ResNet with per-batch stochastic depth, which can skip residual computation.
3. ResNet with per-sample stochastic depth, which computes residuals and masks
   them independently for each sample.
"""

import argparse
import os
import random
from dataclasses import dataclass

import pandas as pd

from resnet_cifar_model import ModelConfig
from train_cifar import train_single_model_cifar100
from utils import plot_histories_cifar100


DEFAULT_CIFAR_SEEDS = [129143, 363801, 548357]


@dataclass(frozen=True)
class ExperimentSpec:
    """Description of one experimental condition."""

    label: str
    directory_name: str
    sd_on: bool
    final_survival_prob: float | None
    stochastic_depth_mode: str


def parse_seed_list(seed_text: str | None, num_seeds: int | None) -> list[int]:
    """Parse explicit seeds or generate random seeds when requested."""
    if seed_text:
        return [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]
    if num_seeds is not None:
        return [random.randint(0, 10**6) for _ in range(num_seeds)]
    return DEFAULT_CIFAR_SEEDS


def write_timing_summary(output_dir: str, seed: int, rows: list[dict[str, float | str | int]]) -> None:
    """Persist a tabular and text summary for one seed."""
    os.makedirs(output_dir, exist_ok=True)
    summary_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "timing_summary.csv")
    txt_path = os.path.join(output_dir, "timing_results.txt")
    summary_df.to_csv(csv_path, index=False)

    baseline_time = float(summary_df.loc[summary_df["mode"] == "none", "total_time_seconds"].iloc[0])
    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("CIFAR-100 Stochastic-Depth Timing Analysis\n")
        file.write("=" * 52 + "\n")
        file.write(f"Seed: {seed}\n\n")
        for row in rows:
            speedup = baseline_time / float(row["total_time_seconds"])
            file.write(f"{row['label']}\n")
            file.write(f"  Mode: {row['mode']}\n")
            file.write(f"  Total training time: {row['total_time_seconds']:.4f} s\n")
            file.write(f"  Average batch time: {row['average_batch_time_seconds']:.6f} s\n")
            file.write(f"  Speedup relative to baseline: {speedup:.4f}x\n\n")

    print(f"Timing summary saved: {csv_path}")
    print(f"Timing report saved: {txt_path}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for the CIFAR-100 experiment."""
    parser = argparse.ArgumentParser(description="Compare CIFAR-100 ResNet training with no SD, SD per batch, and SD per sample.")
    parser.add_argument("--depth", type=int, default=110, help="ResNet depth, e.g. 20, 32, 44, 56, or 110.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs per condition.")
    parser.add_argument("--batch", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival probability for stochastic depth.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing CIFAR-100 data.")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated explicit seeds, e.g. '129143,363801,548357'.")
    parser.add_argument("--num-seeds", type=int, default=None, help="Generate this many random seeds when --seeds is not provided.")
    return parser


def main() -> None:
    """Train all CIFAR-100 experimental conditions and generate comparison plots."""
    args = build_parser().parse_args()
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    print(f"Seeds: {seeds}")

    experiments = [
        ExperimentSpec("No SD", "no_sd", False, 1.0, "none"),
        ExperimentSpec("SD per batch", "sd_per_batch", True, None, "per_batch"),
        ExperimentSpec("SD per sample", "sd_per_sample", True, None, "per_sample"),
    ]

    for seed in seeds:
        log_dfs = []
        training_times = []
        avg_batch_times = []
        labels = []
        timing_rows = []

        for index, spec in enumerate(experiments, start=1):
            print("\n" + "=" * 72)
            print(f"EXPERIMENT {index}: {spec.label}")
            print("=" * 72)

            config = ModelConfig(
                seed=seed,
                depth=args.depth,
                sd_on=spec.sd_on,
                final_survival_prob=args.pL if spec.final_survival_prob is None else spec.final_survival_prob,
                epochs=args.epochs,
                batch_size=args.batch,
                output_dir=os.path.join(args.out, str(seed), spec.directory_name),
                stochastic_depth_mode=spec.stochastic_depth_mode,
            )
            log_df, train_time, avg_batch_time = train_single_model_cifar100(config, data_dir=args.data_dir)

            log_dfs.append(log_df)
            training_times.append(train_time)
            avg_batch_times.append(avg_batch_time)
            labels.append(spec.label)
            timing_rows.append(
                {
                    "seed": seed,
                    "label": spec.label,
                    "mode": spec.stochastic_depth_mode,
                    "total_time_seconds": train_time,
                    "average_batch_time_seconds": avg_batch_time,
                    "final_validation_accuracy": float(log_df["val_accuracy"].iloc[-1]) if not log_df.empty else float("nan"),
                }
            )

        seed_output_dir = os.path.join(args.out, str(seed))
        print("\n" + "=" * 72)
        print("VISUALIZATION AND TIMING SUMMARY")
        print("=" * 72)
        plot_histories_cifar100(log_dfs, labels, training_times, avg_batch_times, seed_output_dir)
        write_timing_summary(seed_output_dir, seed, timing_rows)
        print("Experiment completed for seed " + str(seed))


if __name__ == "__main__":
    main()
