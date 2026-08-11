"""Run the bottleneck ResNet residual-dropout experiment.

A single invocation trains one residual-dropout condition for each seed.  The
training loop, dataloaders, optimizer, scheduler, seeding, and plotting utility
are copied verbatim from the bottleneck stochastic-depth experiment.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import pandas as pd

import resnet_bottleneck_dropout_model as dropout_model
from data_loader import load_dataset_folder, make_dataloaders_folder
from resnet_bottleneck_dropout_model import BottleneckDropoutModelConfig
from utils import plot_histories


sys.modules["resnet_bottleneck_model"] = dropout_model
import train_bottleneck as _train_bottleneck  # noqa: E402
from train_bottleneck import train_bottleneck_optimized  # noqa: E402


_train_bottleneck._experiment_name = lambda config: "residual dropout"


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

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("Bottleneck ResNet Residual-Dropout Timing Analysis\n")
        file.write("=" * 58 + "\n")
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
    """Create the command-line interface for the bottleneck dropout experiment."""
    parser = argparse.ArgumentParser(description="Train bottleneck ResNet with residual dropout.")
    parser.add_argument("--depth", type=int, default=101, help="Bottleneck ResNet depth: 50 or 101.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival-probability analog; max dropout rate is 1 - pL.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--dataset", choices=("caltech256", "google4", "oxford102", "stanford120"), required=True, help="Dataset whose normalization statistics must be used.")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Dataset root containing train and valid folders.")
    parser.add_argument("--normalization-file", type=str, default=None, help="Defaults to data/splits/<dataset>/normalization.json.")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate.")
    parser.add_argument("--num-seeds", "--num_seeds", dest="num_seeds", type=int, default=1, help="Number of random seeds to use.")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated explicit seeds; '129143,363801,548357' matches the SD runs.")
    return parser


def main() -> None:
    """Train the bottleneck residual-dropout condition and plot results."""
    args = build_parser().parse_args()
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    print(f"Seeds: {seeds}")

    normalization_file = args.normalization_file or (
        Path(__file__).resolve().parents[2] / "data" / "splits" / args.dataset / "normalization.json"
    )
    trainset, testset, num_classes = load_dataset_folder(
        data_dir=args.data_dir,
        normalization_file=normalization_file,
    )
    trainloader, testloader = make_dataloaders_folder(trainset, testset, args.batch)
    print(f"\nDataset classes: {num_classes}")
    print(f"Training samples: {len(trainset)}; validation samples: {len(testset)}")

    for seed in seeds:
        print("\n" + "=" * 72)
        print("EXPERIMENT 1: Dropout")
        print("=" * 72)

        config = BottleneckDropoutModelConfig(
            seed=seed,
            depth=args.depth,
            pL=args.pL,
            epochs=args.epochs,
            batch_size=args.batch,
            output_dir=os.path.join(args.out, str(seed), "dropout"),
        )
        # The copied training loop uses this metadata only for its checkpoint
        # filename.  Keeping the loop verbatim avoids training-condition drift.
        config.stochastic_depth_mode = "dropout"
        log_df, train_time, avg_batch_time = train_bottleneck_optimized(
            config,
            trainloader,
            testloader,
            num_classes,
            learning_rate=args.lr,
        )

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
        plot_histories([log_df], ["Dropout"], [train_time], [avg_batch_time], seed_output_dir)
        write_timing_summary(seed_output_dir, seed, timing_rows)
        print("Experiment completed for seed " + str(seed))


if __name__ == "__main__":
    main()
