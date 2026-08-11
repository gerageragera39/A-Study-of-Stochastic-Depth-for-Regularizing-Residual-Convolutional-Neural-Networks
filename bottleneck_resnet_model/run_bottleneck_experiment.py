"""Run the complete bottleneck ResNet stochastic-depth comparison.

A single invocation trains all three experimental conditions for each seed:
baseline without stochastic depth, stochastic depth per batch, and stochastic
depth per sample.
"""

import argparse
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loader import SUPPORTED_BOTTLENECK_DATASETS, load_dataset_folder, make_dataloaders_folder
from resnet_bottleneck_model import BottleneckModelConfig
from train_bottleneck import train_bottleneck_optimized
from utils import plot_histories


@dataclass(frozen=True)
class ExperimentSpec:
    """Description of one experimental condition."""

    label: str
    directory_name: str
    sd_on: bool
    final_survival_prob: float | None
    stochastic_depth_mode: str


def parse_seed_list(seed_text: str | None, num_seeds: int) -> list[int]:
    """Parse explicit seeds or generate random seeds."""
    if seed_text:
        return [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]
    return [random.randint(0, 10**6) for _ in range(num_seeds)]


def write_timing_summary(output_dir: str, seed: int, rows: list[dict[str, float | str | int]]) -> None:
    """Persist a tabular and text timing summary for one seed."""
    os.makedirs(output_dir, exist_ok=True)
    summary_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "timing_summary.csv")
    txt_path = os.path.join(output_dir, "timing_results.txt")
    summary_df.to_csv(csv_path, index=False)

    baseline_time = float(summary_df.loc[summary_df["mode"] == "none", "total_time_seconds"].iloc[0])
    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("Bottleneck ResNet Stochastic-Depth Timing Analysis\n")
        file.write("=" * 58 + "\n")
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
    """Create the command-line interface for the bottleneck experiment."""
    parser = argparse.ArgumentParser(description="Compare bottleneck ResNet training with no SD, SD per batch, and SD per sample.")
    parser.add_argument("--depth", type=int, default=101, help="Bottleneck ResNet depth: 50 or 101.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs per condition.")
    parser.add_argument("--batch", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival probability for stochastic depth.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--dataset", choices=SUPPORTED_BOTTLENECK_DATASETS, required=True, help="Dataset whose normalization statistics must be used.")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Dataset root containing train and valid folders.")
    parser.add_argument("--normalization-file", type=str, default=None, help="Defaults to data/splits/<dataset>/normalization.json.")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate.")
    parser.add_argument("--num-seeds", "--num_seeds", dest="num_seeds", type=int, default=1, help="Number of random seeds to use.")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated explicit seeds, e.g. '10168,20336'.")
    return parser


def main() -> None:
    """Train all bottleneck ResNet experimental conditions and plot results."""
    args = build_parser().parse_args()
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    print(f"Seeds: {seeds}")

    normalization_file = args.normalization_file or (
        Path(__file__).resolve().parents[1] / "data" / "splits" / args.dataset / "normalization.json"
    )
    trainset, testset, num_classes = load_dataset_folder(
        data_dir=args.data_dir,
        normalization_file=normalization_file,
    )
    trainloader, testloader = make_dataloaders_folder(trainset, testset, args.batch)
    print(f"\nDataset classes: {num_classes}")
    print(f"Training samples: {len(trainset)}; validation samples: {len(testset)}")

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

            config = BottleneckModelConfig(
                seed=seed,
                depth=args.depth,
                sd_on=spec.sd_on,
                final_survival_prob=args.pL if spec.final_survival_prob is None else spec.final_survival_prob,
                epochs=args.epochs,
                batch_size=args.batch,
                output_dir=os.path.join(args.out, str(seed), spec.directory_name),
                stochastic_depth_mode=spec.stochastic_depth_mode,
            )
            log_df, train_time, avg_batch_time = train_bottleneck_optimized(
                config,
                trainloader,
                testloader,
                num_classes,
                learning_rate=args.lr,
            )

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
        plot_histories(log_dfs, labels, training_times, avg_batch_times, seed_output_dir)
        write_timing_summary(seed_output_dir, seed, timing_rows)
        print("Experiment completed for seed " + str(seed))


if __name__ == "__main__":
    main()
