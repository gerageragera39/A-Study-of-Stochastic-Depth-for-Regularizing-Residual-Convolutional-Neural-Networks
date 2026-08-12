"""Run CIFAR-100 stochastic-depth bias-variance and gradient-flow experiments."""

from __future__ import annotations

import argparse
import json
import os
import random
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn

try:
    from .analysis import save_aggregate_outputs
    from .data_loader import load_cifar100_split_datasets, make_split_dataloaders
    from .plotting import CONDITION_LABELS, generate_all_plots
    from .resnet_cifar_model import ModelConfig
    from .train_cifar import collect_validation_probabilities, train_single_model_cifar100, _save_probabilities
except ImportError:  # pragma: no cover - direct script fallback
    from analysis import save_aggregate_outputs
    from data_loader import load_cifar100_split_datasets, make_split_dataloaders
    from plotting import CONDITION_LABELS, generate_all_plots
    from resnet_cifar_model import ModelConfig
    from train_cifar import collect_validation_probabilities, train_single_model_cifar100, _save_probabilities

try:
    from cifar_model.model_factory import CIFAR_CONDITIONS, build_cifar_model
    from experiment_utils import file_sha256, validate_checkpoint_file
except Exception:  # pragma: no cover - standalone legacy fallback
    CIFAR_CONDITIONS = ("no_sd", "sd_per_batch", "sd_per_sample")
    build_cifar_model = None
    file_sha256 = None
    validate_checkpoint_file = None


DEFAULT_CIFAR_SEEDS = [111111, 129143, 222222, 363801, 548357]
FINAL_SEED_THRESHOLD = 5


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
    "dropout": ExperimentSpec("Dropout", "dropout", False, None, "none"),
}


def parse_seed_list(seed_values: list[str] | None, num_seeds: int | None) -> list[int]:
    """Parse comma-separated and/or space-separated seeds."""
    if seed_values:
        tokens: list[str] = []
        for value in seed_values:
            tokens.extend(part for part in value.replace(",", " ").split() if part)
        seeds = [int(token) for token in tokens]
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


def parse_conditions(values: list[str] | str | None) -> list[ExperimentSpec]:
    """Parse comma-separated and/or space-separated condition names."""
    if values is None:
        names = ["no_sd", "sd_per_sample"]
    elif isinstance(values, str):
        names = [item for item in values.replace(",", " ").split() if item]
    else:
        names = []
        for value in values:
            names.extend(item for item in value.replace(",", " ").split() if item)
    unknown = [name for name in names if name not in ALL_CONDITIONS]
    if unknown:
        raise ValueError(f"Unknown condition(s): {unknown}. Valid options: {sorted(ALL_CONDITIONS)}")
    return [ALL_CONDITIONS[name] for name in names]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Empirical CIFAR-100 bias-variance analysis for stochastic depth.")
    parser.add_argument("--depth", type=int, default=110, help="ResNet depth, e.g. 20, 32, 44, 56, or 110.")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs per seed and condition.")
    parser.add_argument("--batch", "--batch-size", dest="batch", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--pL", type=float, default=0.5, help="Final survival probability for stochastic depth/dropout schedule.")
    parser.add_argument("--data-dir", type=str, default="data/processed/cifar100", help="Directory containing prepared CIFAR-100 data.")
    parser.add_argument("--split-dir", type=str, default="data/splits/cifar100", help="Directory containing prepared CIFAR train/validation indices.")
    parser.add_argument("--out", type=str, default="results/bias_variance/cifar100/resnet110", help="Output directory.")
    parser.add_argument("--seeds", nargs="*", default=None, help="Space- or comma-separated seed list, e.g. --seeds 129143 363801 or --seeds 129143,363801.")
    parser.add_argument("--num-seeds", type=int, default=None, help="Use/generate this many seeds.")
    parser.add_argument("--eval-every", type=int, default=1, help="Validation frequency in epochs.")
    parser.add_argument("--save-probs-every", type=int, default=0, help="Additionally save validation probabilities every N epochs; default 0 saves only best-validation and final epochs.")
    parser.add_argument("--gradient-log-every", type=int, default=50, help="Log gradient diagnostics every N training batches.")
    parser.add_argument("--disable-compile", action="store_true", default=True, help="Disable torch.compile; default for reproducible gradient hooks.")
    parser.add_argument("--compile-with-gradient-logging", action="store_true", help="Allow torch.compile even when gradient hooks are enabled.")
    parser.add_argument("--conditions", nargs="*", default=["no_sd", "sd_per_sample"], help="Conditions: no_sd sd_per_sample sd_per_batch dropout. Comma-separated legacy form is also accepted.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue remaining runs if a seed/condition fails.")
    parser.add_argument("--analysis-only", action="store_true", help="Skip training and recompute aggregate CSVs and plots from saved predictions.")
    parser.add_argument("--evaluation-mode", choices=["final_epoch", "fixed_common_epoch", "per_seed_best"], default="final_epoch", help="Checkpoint selection for the primary aggregate table. Default uses one final common epoch across all seeds.")
    parser.add_argument("--analysis-epoch", type=int, default=None, help="Required common epoch when --evaluation-mode=fixed_common_epoch.")
    parser.add_argument("--skip-gradient-logging", action="store_true", help="Disable gradient diagnostics for faster runs.")
    parser.add_argument("--prob-dtype", choices=["float16", "float32"], default="float16", help="Saved probability dtype.")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32", help="Training/evaluation precision; match the reused main runs.")
    parser.add_argument("--reuse-main-results-root", default="results", help="Root of main accuracy results to reuse when exact compatible DONE runs exist. Use empty string to disable.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers for bias-variance runs.")
    return parser


def _json_safe_args(args: argparse.Namespace) -> dict[str, Any]:
    return {key: value for key, value in vars(args).items()}


def save_metadata(args: argparse.Namespace, seeds: list[int], specs: list[ExperimentSpec], *, final_ready: bool) -> None:
    os.makedirs(args.out, exist_ok=True)
    config = _json_safe_args(args)
    config["conditions_expanded"] = [asdict(spec) for spec in specs]
    config["uses_prepared_cifar_split"] = True
    config["official_test_used_for_validation"] = False
    config["probability_save_policy"] = "best-validation and final epoch by default; periodic epochs only with --save-probs-every N"
    config["bias_variance_evaluation_mode"] = args.evaluation_mode
    config["bias_variance_evaluation_semantics"] = {
        "final_epoch": "one latest common saved epoch for every selected seed and condition",
        "fixed_common_epoch": "one explicitly selected common epoch for every selected seed and condition",
        "per_seed_best": "per-seed-selected checkpoint analysis; seeds may use different best-validation epochs",
    }
    config["final_experiment_ready"] = bool(final_ready)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
    with open(os.path.join(args.out, "seeds.json"), "w", encoding="utf-8") as file:
        json.dump(
            {
                "seeds": seeds,
                "minimum_final_bias_variance_seeds": FINAL_SEED_THRESHOLD,
                "final_experiment_ready": bool(final_ready),
                "warning": None if final_ready else "Fewer than 5 seeds: valid smoke test, not a final bias-variance experiment.",
            },
            file,
            indent=2,
        )


def _main_run_dir(results_root: str | Path, condition: str, seed: int, batch: int, depth: int) -> Path:
    return Path(results_root) / "cifar" / "cifar100" / f"resnet{depth}" / f"batch_{batch}" / condition / f"seed_{seed}"


def _compatibility_errors(run_config: dict[str, Any], *, spec: ExperimentSpec, args: argparse.Namespace, seed: int) -> list[str]:
    expected = {
        "dataset": "cifar100",
        "condition": spec.directory_name,
        "seed": int(seed),
        "batch_size": int(args.batch),
        "epochs": int(args.epochs),
        "pL": float(args.pL),
        "lr": 0.1,
        "lr_gamma": 0.1,
        "precision": args.precision,
    }
    errors = []
    for key, value in expected.items():
        actual = run_config.get(key)
        if isinstance(value, float):
            if actual is None or abs(float(actual) - value) > 1e-12:
                errors.append(f"{key}: expected {value}, got {actual}")
        elif actual != value:
            errors.append(f"{key}: expected {value}, got {actual}")
    model_spec = run_config.get("model_spec") or {}
    if int(model_spec.get("depth", args.depth)) != int(args.depth):
        errors.append(f"depth: expected {args.depth}, got {model_spec.get('depth')}")
    split_config = run_config.get("dataset_split_config") or {}
    if split_config.get("split_seed", 42) != 42:
        errors.append(f"split_seed: expected 42, got {split_config.get('split_seed')}")
    if run_config.get("compile"):
        errors.append("compiled main run is not reused to avoid _orig_mod/checkpoint prefix ambiguity")
    if list(run_config.get("lr_milestones") or []) != [150, 225]:
        errors.append(f"lr_milestones: expected [150, 225], got {run_config.get('lr_milestones')}")
    if float(run_config.get("momentum", 0.9)) != 0.9 or bool(run_config.get("nesterov", True)) is not True:
        errors.append("optimizer momentum/Nesterov settings differ from the bias-variance pipeline")
    if float(run_config.get("weight_decay", 1e-4)) != 1e-4:
        errors.append(f"weight_decay: expected 0.0001, got {run_config.get('weight_decay')}")
    return errors


def _load_state_dict_strict(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    cleaned = {key.removeprefix("module.").removeprefix("_orig_mod."): value for key, value in state_dict.items()}
    model.load_state_dict(cleaned, strict=True)


def _save_main_checkpoint_probabilities(args: argparse.Namespace, spec: ExperimentSpec, seed: int, checkpoint_path: Path, epoch: int, label: str) -> Path:
    if build_cifar_model is None or validate_checkpoint_file is None:
        raise RuntimeError("Main-run reuse requires cifar_model and experiment_utils modules.")
    checkpoint = validate_checkpoint_file(checkpoint_path, require_optimizer_state=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cifar_model(condition=spec.directory_name, seed=seed, depth=args.depth, pL=args.pL, num_classes=100).to(device)
    _load_state_dict_strict(model, checkpoint["model_state_dict"])
    _, valset, _ = load_cifar100_split_datasets(args.data_dir, args.split_dir)
    generator = torch.Generator().manual_seed(seed)
    val_as_train, valloader, _ = make_split_dataloaders(valset, valset, valset, args.batch, num_workers=args.num_workers, generator=generator)
    del val_as_train
    criterion = nn.CrossEntropyLoss()
    metrics, probs, targets = collect_validation_probabilities(model, valloader, criterion, device, precision=args.precision)
    pred_dir = Path(args.out) / "outputs" / "predictions" / spec.directory_name / f"seed_{seed}"
    prob_path = pred_dir / f"epoch_{int(epoch):03d}_probs.npz"
    _save_probabilities(probs, targets, str(prob_path), int(epoch), int(seed), spec.directory_name, 100, args.prob_dtype)
    print(f"Reused {label} main checkpoint for condition={spec.directory_name}, seed={seed}: {checkpoint_path} -> {prob_path} (val_acc={metrics['val_accuracy']:.4f})")
    return prob_path


def try_reuse_main_run(args: argparse.Namespace, spec: ExperimentSpec, seed: int) -> bool:
    """Reuse compatible main CIFAR checkpoints by generating needed probabilities."""
    if not args.reuse_main_results_root:
        return False
    run_dir = _main_run_dir(args.reuse_main_results_root, spec.directory_name, seed, args.batch, args.depth)
    config_path = run_dir / "run_config.json"
    done_path = run_dir / "DONE"
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_model.pth"
    if not (done_path.exists() and config_path.exists() and best_path.exists() and last_path.exists()):
        return False
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    errors = _compatibility_errors(run_config, spec=spec, args=args, seed=seed)
    if errors:
        reason_path = Path(args.out) / "outputs" / "predictions" / spec.directory_name / f"seed_{seed}" / "reuse_rejected.json"
        reason_path.parent.mkdir(parents=True, exist_ok=True)
        reason_path.write_text(json.dumps({"main_run_dir": str(run_dir), "errors": errors}, indent=2), encoding="utf-8")
        print(f"Main run not reused for condition={spec.directory_name}, seed={seed}: {'; '.join(errors)}")
        return False
    try:
        best_ckpt = validate_checkpoint_file(best_path, require_optimizer_state=False)
        last_ckpt = validate_checkpoint_file(last_path, require_optimizer_state=True)
        manifest = Path(args.split_dir) / "split_manifest.csv"
        local_manifest_hash = file_sha256(manifest) if file_sha256 is not None and manifest.exists() else None
        checkpoint_manifest_hash = best_ckpt.get("split_manifest_hash")
        if not local_manifest_hash or checkpoint_manifest_hash != local_manifest_hash:
            raise ValueError(f"split manifest hash mismatch: local={local_manifest_hash}, checkpoint={checkpoint_manifest_hash}")
        best_epoch = int(best_ckpt.get("epoch", best_ckpt.get("best_epoch", 0)))
        final_epoch = int(last_ckpt.get("completed_epoch", last_ckpt.get("epoch", args.epochs)))
        _save_main_checkpoint_probabilities(args, spec, seed, best_path, best_epoch, "best-validation")
        if final_epoch != best_epoch:
            _save_main_checkpoint_probabilities(args, spec, seed, last_path, final_epoch, "final")
        selection_path = Path(args.out) / "outputs" / "predictions" / spec.directory_name / f"seed_{seed}" / "checkpoint_selection.json"
        selection_path.write_text(json.dumps({"best_validation_epoch": best_epoch, "final_epoch": final_epoch}, indent=2), encoding="utf-8")
    except Exception as exc:
        reason_path = Path(args.out) / "outputs" / "predictions" / spec.directory_name / f"seed_{seed}" / "reuse_rejected.json"
        reason_path.parent.mkdir(parents=True, exist_ok=True)
        reason_path.write_text(
            json.dumps({"main_run_dir": str(run_dir), "errors": [f"{type(exc).__name__}: {exc}"]}, indent=2),
            encoding="utf-8",
        )
        print(f"Main run reuse failed for condition={spec.directory_name}, seed={seed}; training the missing run: {exc}")
        return False
    return True


def _config_for_spec(args: argparse.Namespace, spec: ExperimentSpec, seed: int) -> ModelConfig:
    return ModelConfig(
        seed=seed,
        depth=args.depth,
        sd_on=spec.sd_on,
        final_survival_prob=args.pL if spec.final_survival_prob is None else spec.final_survival_prob,
        epochs=args.epochs,
        batch_size=args.batch,
        output_dir=args.out,
        stochastic_depth_mode=spec.stochastic_depth_mode,
    )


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
            try:
                if try_reuse_main_run(args, spec, seed):
                    timing_rows.append({"condition": spec.directory_name, "label": spec.label, "seed": seed, "reused_main_run": True})
                    continue
                config = _config_for_spec(args, spec, seed)
                log_df, train_time, avg_batch_time = train_single_model_cifar100(
                    config,
                    data_dir=args.data_dir,
                    split_dir=args.split_dir,
                    condition=spec.directory_name,
                    condition_label=spec.label,
                    root_output_dir=args.out,
                    eval_every=args.eval_every,
                    save_probs_every=args.save_probs_every,
                    gradient_log_every=args.gradient_log_every,
                    compile_model=compile_model,
                    skip_gradient_logging=args.skip_gradient_logging,
                    prob_dtype=args.prob_dtype,
                    precision=args.precision,
                    use_prepared_split=True,
                    num_workers=args.num_workers,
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
                        "reused_main_run": False,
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
    if "evaluation_mode" in df.columns:
        final = df.set_index("condition")
        print(f"Evaluation mode: {df['evaluation_mode'].iloc[0]}")
    else:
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


def main() -> None:
    args = build_parser().parse_args()
    specs = parse_conditions(args.conditions)
    if args.evaluation_mode == "fixed_common_epoch" and args.analysis_epoch is None:
        raise SystemExit("--analysis-epoch is required with --evaluation-mode=fixed_common_epoch")
    if args.evaluation_mode != "fixed_common_epoch" and args.analysis_epoch is not None:
        raise SystemExit("--analysis-epoch is only valid with --evaluation-mode=fixed_common_epoch")
    seeds = parse_seed_list(args.seeds, args.num_seeds)
    os.makedirs(args.out, exist_ok=True)
    final_ready = len(seeds) >= FINAL_SEED_THRESHOLD
    print(f"Seeds: {seeds}")
    if not final_ready:
        print("WARNING: Bias-variance estimates are noisy with fewer than 5 seeds; this is a smoke/technical run, not a final experiment.")
    save_metadata(args, seeds, specs, final_ready=final_ready)

    if not args.analysis_only:
        run_training(args, seeds, specs)
    else:
        print("Analysis-only mode: skipping training and using existing saved predictions.")

    aggregate_df = save_aggregate_outputs(
        args.out,
        conditions=[spec.directory_name for spec in specs],
        evaluation_mode=args.evaluation_mode,
        fixed_epoch=args.analysis_epoch,
    )
    generate_all_plots(args.out)
    print_final_summary(aggregate_df)


if __name__ == "__main__":
    main()
