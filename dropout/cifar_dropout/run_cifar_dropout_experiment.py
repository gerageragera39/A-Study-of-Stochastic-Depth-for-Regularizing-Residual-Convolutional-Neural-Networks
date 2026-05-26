"""Run the CIFAR-100 residual-dropout experiment.

A single invocation trains one residual-dropout condition for each seed.  The
training loop, dataloaders, optimizer, scheduler, seeding, and plotting utility
are copied verbatim from the CIFAR stochastic-depth experiment.
"""

import argparse
import os
import random
import sys

import pandas as pd

import resnet_cifar_dropout_model as dropout_model
from resnet_cifar_dropout_model import DropoutModelConfig
from utils import plot_histories_cifar100


sys.modules["resnet_cifar_model"] = dropout_model
import train_cifar as _train_cifar  # noqa: E402
from train_cifar import train_single_model_cifar100  # noqa: E402


_train_cifar._experiment_name = lambda config: "residual dropout"

DEFAULT_CIFAR_SEEDS = [129143, 363801, 548357]


def parse_seed_list(seed_text: str | None, num_seeds: int | None) -> list[int]:
    """Parse explicit seeds, generate random seeds, or use the CIFAR defaults."""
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

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("CIFAR-100 Residual-Dropout Timing Analysis\n")
        file.write("=" * 52 + "\n")
        file.write(f"Seed: {seed}\n\n")
        for row in rows:
            file.write(f"{row['label']}\n")
            file.write(f"  Mode: {row['mode']}\n")
            file.write(f"  Total training time: {row['total_time_seconds']:.4f} s\n")
            file.write(f"  Average batch time: {row['average_batch_time_seconds']:.6f} s\n")
            file.write(f"  Speedup relative to baseline: {row['speedup']:.4f}x\n\n")

    print(f"Timing summary saved: {csv_path}")
    print(f"Timing report saved: {txt_path}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for the CIFAR-100 dropout experiment."""
    parser = argparse.ArgumentParser(description="Train CIFAR-100 ResNet with residual dropout.")
    parser.add_argument("--depth", type=int, default=110, help="ResNet depth, e.g. 20, 32, 44, 56, or 110.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival-probability analog; max dropout rate is 1 - pL.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing CIFAR-100 data.")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated explicit seeds, e.g. '129143,363801,548357'.")
    parser.add_argument("--num-seeds", type=int, default=None, help="Generate this many random seeds when --seeds is not provided.")
    return parser


def main() -> None:
    """Train the CIFAR-100 residual-dropout condition and generate plots."""
    args = build_parser().parse_args()
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    print(f"Seeds: {seeds}")

    for seed in seeds:
        print("\n" + "=" * 72)
        print("EXPERIMENT 1: Dropout")
        print("=" * 72)

        config = DropoutModelConfig(
            seed=seed,
            depth=args.depth,
            pL=args.pL,
            epochs=args.epochs,
            batch_size=args.batch,
            output_dir=os.path.join(args.out, str(seed), "dropout"),
        )
        log_df, train_time, avg_batch_time = train_single_model_cifar100(config, data_dir=args.data_dir)

        seed_output_dir = os.path.join(args.out, str(seed))
        timing_rows = [
            {
                "seed": seed,
                "label": "Dropout",
                "mode": "dropout",
                "total_time_seconds": train_time,
                "average_batch_time_seconds": avg_batch_time,
                "speedup": 1.0,
                "final_validation_accuracy": float(log_df["val_accuracy"].iloc[-1]) if not log_df.empty else float("nan"),
            }
        ]

        print("\n" + "=" * 72)
        print("VISUALIZATION AND TIMING SUMMARY")
        print("=" * 72)
        plot_histories_cifar100([log_df], ["Dropout"], [train_time], [avg_batch_time], seed_output_dir)
        write_timing_summary(seed_output_dir, seed, timing_rows)
        print("Experiment completed for seed " + str(seed))


if __name__ == "__main__":
    main()
