"""Run CIFAR-100 stochastic-depth bias-variance and gradient-flow experiments."""

from __future__ import annotations

import argparse
import json
import os
import random
import traceback
from dataclasses import asdict, dataclass

import pandas as pd

from analysis import save_aggregate_outputs
from plotting import CONDITION_LABELS, generate_all_plots
from resnet_cifar_model import ModelConfig
from train_cifar import train_single_model_cifar100


DEFAULT_CIFAR_SEEDS = [129143, 363801, 548357]


@dataclass(frozen=True)
class ExperimentSpec:
    label: str
    directory_name: str
    sd_on: bool
    final_survival_prob: float | None
    stochastic_depth_mode: str


ALL_CONDITIONS = {
    "no_sd": ExperimentSpec("No SD", "no_sd", False, 1.0, "none"),
    "sd_per_sample": ExperimentSpec("SD per sample", "sd_per_sample", True, None, "per_sample"),
    "sd_per_batch": ExperimentSpec("SD per batch", "sd_per_batch", True, None, "per_batch"),
}


def parse_seed_list(seed_text: str | None, num_seeds: int | None) -> list[int]:
    """Parse explicit seeds or create a reproducible seed list."""
    if seed_text:
        seeds = [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]
    else:
        seeds = list(DEFAULT_CIFAR_SEEDS)
    if num_seeds is not None:
        if num_seeds <= len(seeds):
            seeds = seeds[:num_seeds]
        else:
            rng = random.Random(20240530)
            used = set(seeds)
            while len(seeds) < num_seeds:
                candidate = rng.randint(0, 10**6)
                if candidate not in used:
                    seeds.append(candidate)
                    used.add(candidate)
    return seeds


def parse_conditions(text: str) -> list[ExperimentSpec]:
    names = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [name for name in names if name not in ALL_CONDITIONS]
    if unknown:
        raise ValueError(f"Unknown condition(s): {unknown}. Valid options: {sorted(ALL_CONDITIONS)}")
    return [ALL_CONDITIONS[name] for name in names]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Empirical CIFAR-100 bias-variance analysis for stochastic depth.")
    parser.add_argument("--depth", type=int, default=110, help="ResNet depth, e.g. 20, 32, 44, 56, or 110.")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs per seed and condition.")
    parser.add_argument("--batch", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival probability for stochastic depth.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing local CIFAR-100 data.")
    parser.add_argument("--out", type=str, default="results/bias_variance_cifar100", help="Output directory.")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list, e.g. '129143,363801,548357'.")
    parser.add_argument("--num-seeds", type=int, default=None, help="Use/generate this many seeds.")
    parser.add_argument("--eval-every", type=int, default=1, help="Validation frequency in epochs.")
    parser.add_argument("--save-probs-every", type=int, default=1, help="Validation probability saving frequency in epochs.")
    parser.add_argument("--gradient-log-every", type=int, default=50, help="Log gradient diagnostics every N training batches.")
    parser.add_argument("--disable-compile", action="store_true", help="Disable torch.compile.")
    parser.add_argument(
        "--compile-with-gradient-logging",
        action="store_true",
        help="Allow torch.compile even when gradient hooks are enabled. Hooks may fail; parameter norms still log when possible.",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default="no_sd,sd_per_sample",
        help="Comma-separated conditions: no_sd,sd_per_sample,sd_per_batch.",
    )
    parser.add_argument("--continue-on-error", action="store_true", help="Continue remaining runs if a seed/condition fails.")
    parser.add_argument("--analysis-only", action="store_true", help="Skip training and recompute aggregate CSVs and plots from saved predictions.")
    parser.add_argument("--skip-gradient-logging", action="store_true", help="Disable gradient diagnostics for faster runs.")
    parser.add_argument("--prob-dtype", choices=["float16", "float32"], default="float16", help="Saved probability dtype.")
    return parser


def _json_safe_args(args: argparse.Namespace) -> dict:
    return {key: value for key, value in vars(args).items()}


def save_metadata(args: argparse.Namespace, seeds: list[int], specs: list[ExperimentSpec]) -> None:
    os.makedirs(args.out, exist_ok=True)
    config = _json_safe_args(args)
    config["conditions_expanded"] = [asdict(spec) for spec in specs]
    for filename in ["config.json", "seeds.json"]:
        existing_path = os.path.join(args.out, filename)
        if os.path.exists(existing_path):
            print(f"WARNING: Overwriting metadata file: {existing_path}")
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
    with open(os.path.join(args.out, "seeds.json"), "w", encoding="utf-8") as file:
        json.dump({"seeds": seeds, "recommended": "Use at least 5 and ideally 10 independent seeds for the final analysis."}, file, indent=2)


def run_training(args: argparse.Namespace, seeds: list[int], specs: list[ExperimentSpec]) -> pd.DataFrame:
    timing_rows = []
    compile_model = (not args.disable_compile) and (args.skip_gradient_logging or args.compile_with_gradient_logging)
    if not args.skip_gradient_logging and not args.disable_compile and not args.compile_with_gradient_logging:
        compile_model = False
        print("Gradient logging is enabled; torch.compile will be disabled by default for hook robustness.")

    for spec in specs:
        for seed in seeds:
            print("\n" + "=" * 80)
            print(f"CONDITION: {spec.label} | seed={seed}")
            print("=" * 80)
            config = ModelConfig(
                seed=seed,
                depth=args.depth,
                sd_on=spec.sd_on,
                final_survival_prob=args.pL if spec.final_survival_prob is None else spec.final_survival_prob,
                epochs=args.epochs,
                batch_size=args.batch,
                output_dir=args.out,
                stochastic_depth_mode=spec.stochastic_depth_mode,
            )
            try:
                log_df, train_time, avg_batch_time = train_single_model_cifar100(
                    config,
                    data_dir=args.data_dir,
                    condition=spec.directory_name,
                    condition_label=spec.label,
                    root_output_dir=args.out,
                    eval_every=args.eval_every,
                    save_probs_every=args.save_probs_every,
                    gradient_log_every=args.gradient_log_every,
                    compile_model=compile_model,
                    skip_gradient_logging=args.skip_gradient_logging,
                    prob_dtype=args.prob_dtype,
                )
                final_val_acc = float(log_df["val_accuracy"].dropna().iloc[-1]) if not log_df["val_accuracy"].dropna().empty else float("nan")
                timing_rows.append(
                    {
                        "condition": spec.directory_name,
                        "label": spec.label,
                        "seed": seed,
                        "total_time_seconds": train_time,
                        "average_batch_time_seconds": avg_batch_time,
                        "final_validation_accuracy": final_val_acc,
                    }
                )
            except Exception as exc:
                print(f"ERROR: Failed run condition={spec.directory_name}, seed={seed}: {exc}")
                traceback.print_exc()
                if not args.continue_on_error:
                    raise
    timing_df = pd.DataFrame(timing_rows)
    if not timing_df.empty:
        timing_path = os.path.join(args.out, "outputs", "training_runs_summary.csv")
        os.makedirs(os.path.dirname(timing_path), exist_ok=True)
        timing_df.to_csv(timing_path, index=False)
        print(f"Training timing summary saved: {timing_path}")
    return timing_df


def print_final_summary(df: pd.DataFrame) -> None:
    print("\nFINAL EMPIRICAL BIAS-VARIANCE SUMMARY")
    print("=" * 37)
    if df.empty:
        print("No aggregate rows were produced.")
        return
    final = df.loc[df.groupby("condition")["epoch"].idxmax()].set_index("condition")
    for condition, row in final.iterrows():
        print(f"Condition: {CONDITION_LABELS.get(condition, condition)}")
        print(f"  final mean single acc: {row['mean_single_acc']:.6f}")
        print(f"  final ensemble acc: {row['ensemble_acc']:.6f}")
        print(f"  final brier: {row['brier']:.6f}")
        print(f"  final bias2_proxy: {row['bias2_proxy']:.6f}")
        print(f"  final variance: {row['variance']:.6f}")
        print(f"  final residual: {row['residual']:.6e}")
        print()

    if "no_sd" in final.index and "sd_per_sample" in final.index:
        delta = final.loc["sd_per_sample"] - final.loc["no_sd"]
        print("DELTAS: SD - No SD")
        print(f"  delta accuracy: {delta['mean_single_acc']:.6f}")
        print(f"  delta ensemble accuracy: {delta['ensemble_acc']:.6f}")
        print(f"  delta brier: {delta['brier']:.6f}")
        print(f"  delta bias2_proxy: {delta['bias2_proxy']:.6f}")
        print(f"  delta variance: {delta['variance']:.6f}")
        if delta["variance"] < 0 and delta["bias2_proxy"] >= -1e-3 and delta["brier"] < 0:
            print(
                "Interpretation: stochastic depth appears to improve validation performance mainly by reducing "
                "the empirical variance component of the Brier risk."
            )
        else:
            print(
                "Interpretation: the empirical bias-variance evidence is mixed or neutral; inspect the full curves "
                "before attributing stochastic-depth gains mainly to variance reduction."
            )


def main() -> None:
    args = build_parser().parse_args()
    specs = parse_conditions(args.conditions)
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    os.makedirs(args.out, exist_ok=True)
    print(f"Seeds: {seeds}")
    if len(seeds) < 5:
        print("WARNING: Bias-variance estimates are noisy with fewer than 5 seeds; use 5+ and ideally 10 seeds for the final run.")
    save_metadata(args, seeds, specs)

    if not args.analysis_only:
        run_training(args, seeds, specs)
    else:
        print("Analysis-only mode: skipping training and using existing saved predictions.")

    aggregate_df = save_aggregate_outputs(args.out, conditions=[spec.directory_name for spec in specs])
    generate_all_plots(args.out)
    print_final_summary(aggregate_df)


if __name__ == "__main__":
    main()
