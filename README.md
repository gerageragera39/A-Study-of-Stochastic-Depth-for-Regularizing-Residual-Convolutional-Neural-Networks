# Stochastic Depth Thesis Experiments

This repository contains the code for the thesis project **"A Study of Stochastic Depth for Regularizing Residual Convolutional Neural Networks"**.  The current accuracy pipeline trains one model per process and compares four conditions under the same data split, seed, optimizer, scheduler, precision, logging, and checkpoint implementation within each architecture family.

Final experiment precision is **undecided**. The safe CLI default is `fp32`. The A100 smoke/benchmark path supports `bf16`, and `fp16` is available with gradient scaling. Do not mix precision settings between compared conditions.

## Repository structure

```text
.
├── configs/
│   └── datasets.yaml                    # Dataset locations and split policies; project-relative paths only
├── scripts/
│   ├── prepare_datasets.py              # Deterministic split/materialization/manifest/archive preparation
│   ├── submit_experiment.py             # SLURM array submit helper; one seed per task
│   ├── aggregate_results.py             # Dataset-specific aggregation after runs are complete
│   ├── evaluate_missing_tests.py        # Test-only recovery for runs with best_model.pth but no DONE
│   ├── show_experiment_status.py        # Status summary grouped by batch, condition, seed
│   └── slurm/
│       ├── cifar_train.slurm            # CIFAR ResNet-110 launcher
│       └── bottleneck_train.slurm       # Bottleneck ResNet-101 launcher
├── experiment_utils/                    # Shared checkpoint, RNG, metrics, status, precision, env helpers
├── cifar_model/
│   ├── train.py                         # New atomic CIFAR-100 ResNet-110 entry point
│   ├── model_factory.py                 # no_sd/sd_per_batch/sd_per_sample/dropout factory
│   ├── data_loader.py                   # CIFAR split-index datasets and transforms
│   └── resnet_cifar_model.py            # CIFAR stochastic-depth model implementation
├── bottleneck_resnet_model/
│   ├── train.py                         # New atomic bottleneck ResNet-101 entry point
│   ├── model_factory.py                 # no_sd/sd_per_batch/sd_per_sample/dropout factory
│   ├── data_loader.py                   # Processed ImageFolder train/val/test loaders
│   └── resnet_bottleneck_model.py       # Bottleneck stochastic-depth implementation
├── dropout/                             # Residual-dropout model implementations used by factories
├── cifar_bias_variance_experiment/      # Separate Priority-2 bias-variance/gradient-flow experiment
├── tests/                               # Smoke/unit tests for splits, models, checkpoints, training, aggregation
├── README.md
├── MIGRATION.md
└── requirements.txt
```

The architecture families intentionally stay separate:

- **CIFAR pipeline**: ResNet-110, CIFAR-100, 32x32 inputs, CIFAR-specific transforms and training loop.
- **Bottleneck pipeline**: ResNet-101, Caltech-256, Google-4, Oxford Flowers-102, Stanford Dogs-120, 224x224 RGB processed images, bottleneck-specific transforms and training loop.

Only infrastructure is shared through `experiment_utils/`: checkpointing, CSV logging, status files, seed/RNG helpers, precision helpers, environment metadata, timing, and atomic file writes.

## Current local data inspection

`data/` is treated as local input data and is not committed. The repository currently contains raw-looking local folders, but no prepared `data/splits/` or `data/processed/` outputs were present during documentation verification.

Observed local structure:

| Dataset key | Observed local path | Observation |
| --- | --- | --- |
| `cifar100` | `data/cifar100/{train,test,meta,file.txt}` | Official pickle layout is present. Dry-run found 17 cross-label conflicts and 4 same-label duplicate groups crossing official train/test. Preparation is blocked because the latter conflicts with simultaneously keeping the official test untouched and keeping duplicate groups in one split. |
| `caltech256` | `data/caltech256/` | The nested `256_ObjectCategories` tree contains 256 object classes; clutter is explicitly excluded. Full dry-run found 2 cross-label SHA-256 conflicts, so materialization is blocked pending review. |
| `google4` | `data/google4/{train,test}/...` | Old train/test folders are present. Training labels include misspelled aliases; the config normalizes them to four canonical classes. |
| `oxford102` | `data/flower102/{train,valid,test}/...` | Existing counts are 6552/818/819 with 102 classes and are never resplit. Full dry-run found one exact duplicate group crossing existing splits, so preparation is blocked pending review. |
| `stanford120` | `data/stanford120/{train_data.mat,test_data.mat}` | Only `.mat` files were observed; no image files were found. Preparation is blocked locally unless image files are added or metadata can be mapped to images. |

Run a dataset dry run before writing processed data:

```bash
python scripts/prepare_datasets.py --dry-run --dataset cifar100
python scripts/prepare_datasets.py --dry-run --dataset oxford102
```

A full dry run hashes images and can take a long time on WSL/network filesystems.

## Dataset preparation

Configuration lives in [`configs/datasets.yaml`](configs/datasets.yaml). The file is JSON-compatible YAML and stores only project-relative paths.

Prepare one dataset or all datasets:

```bash
python scripts/prepare_datasets.py --dataset cifar100
python scripts/prepare_datasets.py --dataset all
```

Useful options:

```bash
python scripts/prepare_datasets.py \
  --dataset oxford102 \
  --split-seed 42 \
  --link-mode copy \
  --create-archive
```

Preparation rules:

- Raw data is never modified.
- Processed large-image datasets are written under `data/processed/<dataset>/train|val|test/<class>/`.
- Split metadata is written under `data/splits/<dataset>/`.
- Optional archives are written as `data/archives/<dataset>.tar` for node-local extraction.
- `split_seed` defaults to `42` and is independent of training seeds.
- Custom folder splits are deterministic and stratified after dataset-specific exact-deduplication. Same-label groups retain one deterministic representative; all copies in a cross-label conflict group are excluded without guessing a label.
- Official CIFAR-100 and Stanford Dogs benchmark anomalies are diagnostic-only because their official benchmark membership must remain unchanged.
- Manifests use relative paths.
- Random augmentation is never precomputed. Random crops/flips/jitter run only in training DataLoaders.
- Large-image preparation verifies readability, converts to RGB when required, applies deterministic resize/center crop to the configured 224x224 target, and avoids re-encoding images that already satisfy the processed contract.

Each prepared dataset writes:

```text
data/splits/<dataset>/split_manifest.csv
data/splits/<dataset>/split_summary.csv
data/splits/<dataset>/class_to_idx.json
data/splits/<dataset>/split_config.json
```

CIFAR-100 also writes:

```text
data/splits/cifar100/train_indices.npy
data/splits/cifar100/val_indices.npy
data/splits/cifar100/same_label_duplicates.csv
data/splits/cifar100/cross_label_identical_images.csv
data/splits/cifar100/official_train_test_duplicates.csv
```

Verify a completed preparation independently:

```bash
python scripts/verify_prepared_dataset.py \
  --dataset google4 \
  --data-root data/processed/google4 \
  --split-dir data/splits/google4 \
  --verify-hashes
```

### Split policies

| Dataset | Policy |
| --- | --- |
| CIFAR-100 | Official train pickle (50,000) is split into 45,000 train and 5,000 validation: 450/50 images per class. Official test pickle (10,000) is untouched and is used only once for final test. Exact-image anomalies are reported but never alter samples, labels, or official membership. CIFAR is not exported to JPEG/PNG. |
| Caltech-256 | `data/caltech256` contains `001.ak47` through `257.clutter`. The pipeline uses 256 object classes, excludes clutter, retains one same-label duplicate representative, excludes complete cross-label conflict groups, then applies deterministic stratified 70/15/15. |
| Google-4 | Merge all labeled images from old train/test folders, normalize configured class aliases, deduplicate before a deterministic stratified 80/10/10 split. Unlabeled demo images are excluded from quantitative accuracy. |
| Oxford Flowers-102 | Preserve the existing train/valid/test membership and normalize `valid` to `val`. Same-label cross-split duplicates are resolved with `test > val > train`; no image is moved or randomly resplit. |
| Stanford Dogs-120 | `train_data.mat`/`test_data.mat` map all 20,580 local images: 12,000 official train and 8,580 untouched official test across 120 classes. Official train is split approximately 90/10 with seed 42. Missing/unmatched metadata blocks preparation rather than silently selecting fallback. Official exact-image anomalies are diagnostic-only. |

### Transform policy

CIFAR training transform:

- `RandomCrop(32, padding=4)`
- `RandomHorizontalFlip()`
- `ToTensor()`
- CIFAR-100 normalization `(0.5071, 0.4867, 0.4408) / (0.2675, 0.2565, 0.2761)`

CIFAR validation/test transform:

- `ToTensor()`
- same normalization

Bottleneck training transform on processed 224x224 RGB images:

- `RandomRotation(15)`
- `RandomHorizontalFlip()`
- `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)`
- `ToTensor()`
- dataset-specific RGB normalization loaded from `data/splits/<dataset>/normalization.json`

Bottleneck validation/test transform:

- `ToTensor()`
- the same dataset-specific normalization computed from the training split

## Training conditions

Each atomic Python process trains exactly one:

```text
dataset x batch_size x condition x training_seed
```

Supported conditions:

| CLI condition | Meaning |
| --- | --- |
| `no_sd` | Full residual network; all residual branches are evaluated. |
| `sd_per_batch` | One Bernoulli decision per residual block for the whole mini-batch. Dropped residual branches are skipped; shortcuts still run. |
| `sd_per_sample` | Independent Bernoulli mask per sample and residual block. The residual branch is computed for the batch, scaled by `1 / survival_prob`, and masked per sample during training. Inference uses the full network. |
| `dropout` | Residual-dropout baseline. Every residual branch is evaluated, and `nn.Dropout` is applied to the residual output before shortcut addition. |

Stochastic depth and residual dropout use complementary schedules for residual block `l` in a network with `L` residual blocks:

```text
survival_prob_l = 1 - (l / L) * (1 - pL)
drop_rate_l = (l / L) * (1 - pL)
```

Here `l` is one-based from `1` to `L`; zero-based Python code uses `l = block_index + 1`. The conceptual input `H_0` has survival probability `1.0`. The first residual block instead has survival probability `1 - (1 / L) * (1 - pL)`.

The shared model factories reset RNGs before model construction so shared trainable parameters start from the same seed-specific initialization across conditions. Stochastic depth and residual dropout add no trainable parameters. The run stores a shared parameter hash in `run_config.json`.

## Main training commands

For direct Python commands, `--output-dir` is the safest way to select the exact run directory. The trainers also support `--active-results-root` or `ACTIVE_RESULTS_ROOT`/`HPCVAULT`; the SLURM launcher passes an exact `--output-dir` for each array task. Training refuses to start without a writable persistent results path. Do not store the only copy of metrics/checkpoints in `$TMPDIR`.

### CIFAR-100 ResNet-110

```bash
python -m cifar_model.train \
  --dataset cifar100 \
  --condition sd_per_sample \
  --epochs 300 \
  --batch-size 256 \
  --seed 20917 \
  --pL 0.5 \
  --precision fp32 \
  --data-dir data/processed/cifar100 \
  --split-dir data/splits/cifar100 \
  --output-dir results/cifar/cifar100/resnet110/batch_256/sd_per_sample/seed_20917
```

### Bottleneck ResNet-101

```bash
python -m bottleneck_resnet_model.train \
  --dataset oxford102 \
  --condition sd_per_sample \
  --epochs 300 \
  --batch-size 256 \
  --seed 20917 \
  --pL 0.5 \
  --precision fp32 \
  --data-root data/processed/oxford102 \
  --output-dir results/bottleneck/oxford102/resnet101/batch_256/sd_per_sample/seed_20917
```

Common CLI options:

```text
--dataset
--condition
--epochs
--lr
--lr-milestones
--lr-gamma
--batch-size
--seed
--pL
--num-workers
--precision {fp32,bf16,fp16}
--output-dir
--active-results-root
--archive-results-root
--resume
--checkpoint-every
--performance-mode
--deterministic
--compile
--benchmark-epochs
--test-only
--smoke-test
```

Defaults for final accuracy runs are 300 epochs, no early stopping, `MultiStepLR` milestones at 50% and 75% of epochs (`[150, 225]` for 300), gamma `0.1`, SGD, momentum `0.9`, Nesterov, weight decay `1e-4`, `pL=0.5`, and `fp32` precision. Preserve any dataset-family differences through each pipeline's CLI/defaults; do not silently mix CIFAR and bottleneck training loops.

`--compile` is optional and off by default. Final thesis runs should not use `torch.compile` unless explicitly re-approved, because compiled wrappers complicate hooks, checkpoint keys, and reproducibility.

### Precision and A100 modes

- `--precision fp32`: safe default; no autocast/scaler.
- `--precision bf16`: CUDA autocast to bfloat16; no GradScaler; recommended for A100 smoke benchmarking before final precision is chosen.
- `--precision fp16`: CUDA autocast to float16 with GradScaler.
- `--performance-mode`: enables performance-oriented settings such as cuDNN benchmark; use consistently for timing comparisons.
- `--deterministic`: debugging mode; mutually exclusive with performance mode and not comparable to performance timing results.

Before choosing final precision, run short fp32 vs bf16 smoke/benchmark comparisons and inspect finite loss, NaN/Inf absence, runtime, peak memory, samples/s, and approximate validation behavior. This is a technical smoke test, not a scientific result.

Benchmark example:

```bash
python -m bottleneck_resnet_model.train \
  --dataset oxford102 \
  --condition no_sd \
  --epochs 300 \
  --benchmark-epochs 10 \
  --batch-size 256 \
  --seed 20917 \
  --precision bf16 \
  --performance-mode \
  --data-root data/processed/oxford102 \
  --output-dir results_benchmark/bottleneck/oxford102/resnet101/batch_256/no_sd/seed_20917
```

Benchmark mode writes `benchmark_report.json` with epoch/runtime projection, peak CUDA memory, throughput, validation/test timing, checkpoint save timing/size, finite-metric status, and persistent-output checks. It does not create `DONE` and must use `results_benchmark/`, not final experiment directories.

## Output structure

Runs write recoverable results directly to persistent active storage:

```text
results/
├── cifar/
│   └── cifar100/resnet110/batch_256/<condition>/seed_<seed>/
│       ├── metrics.csv
│       ├── run_config.json
│       ├── status.json
│       ├── best_model.pth
│       ├── last_model.pth
│       └── DONE
├── bottleneck/
│   ├── caltech256/resnet101/batch_256/<condition>/seed_<seed>/
│   ├── google4/resnet101/batch_256/<condition>/seed_<seed>/
│   ├── oxford102/resnet101/batch_256/<condition>/seed_<seed>/
│   └── stanford120/resnet101/batch_256/<condition>/seed_<seed>/
├── bias_variance/cifar100/resnet110/
└── aggregate/<dataset>/
```

Each run has one `metrics.csv`. Epoch rows contain train/validation metrics and leave test columns empty. After training finishes, the trainer loads `best_model.pth`, evaluates the untouched test split once, and appends one `record_type=test` row.

Top-1 is always computed. Top-5 is computed only when `num_classes >= 5`; for Google-4 it stays empty/NaN and is never replaced by top-4.

## Checkpoints, resume, signals, and DONE

Each run keeps only two current checkpoint files:

- `best_model.pth`: selected by validation top-1 only; ties use lower validation loss, then earlier epoch.
- `last_model.pth`: overwritten every `--checkpoint-every` epochs and at controlled termination; includes optimizer, scheduler, AMP scaler when used, RNG states, DataLoader generator state, global step, and current best metrics.

Checkpoint files contain primitive dictionaries and tensor state dicts only. They do not store full Python model objects, custom config instances, `DataParallel` prefixes, or `_orig_mod` prefixes from compiled wrappers. New checkpoints are validated with `weights_only=True` load paths.

Resume example:

```bash
python -m bottleneck_resnet_model.train \
  --dataset oxford102 \
  --condition sd_per_sample \
  --batch-size 256 \
  --seed 20917 \
  --precision fp32 \
  --data-root data/processed/oxford102 \
  --output-dir results/bottleneck/oxford102/resnet101/batch_256/sd_per_sample/seed_20917 \
  --resume
```

The SLURM launchers request `#SBATCH --signal=B:USR1@600`. The trainers handle `SIGUSR1`, `SIGTERM`, and `KeyboardInterrupt` at safe points by flushing metrics, atomically saving `last_model.pth`, marking `status.json` as `interrupted`, and exiting without `DONE`.

`DONE` is created only after:

1. all requested epochs finish,
2. `best_model.pth` and `last_model.pth` validate,
3. final test evaluation is appended,
4. metrics are finite,
5. required active result files exist.

If training completed but test evaluation was missed, recover without retraining:

```bash
python scripts/evaluate_missing_tests.py \
  --dataset oxford102 \
  --results-dir results \
  --batch-size 256 \
  --conditions sd_per_sample \
  --seeds 20917 \
  --data-root data/processed/oxford102
```

## Status inspection

```bash
python scripts/show_experiment_status.py \
  --dataset oxford102 \
  --results-dir results
```

`status.json` states are `pending`, `running`, `interrupted`, `failed`, `training_complete`, `test_complete`, and `archived`.

## SLURM submission

Submit helpers launch one SLURM array per condition. Each array task receives exactly one seed and trains exactly one model.

```bash
python scripts/submit_experiment.py \
  --dataset oxford102 \
  --batch-size 256 \
  --condition sd_per_sample \
  --seeds 20917 565473 75025 \
  --precision bf16 \
  --time 23:50:00 \
  --active-results-root "$HPCVAULT/results" \
  --conda-env "$NHR_CONDA_ENV"
```

Multiple conditions are allowed, but the helper submits a separate array per condition:

```bash
python scripts/submit_experiment.py \
  --dataset oxford102 \
  --batch-size 256 \
  --conditions no_sd sd_per_batch sd_per_sample dropout \
  --seeds 20917 565473 75025 \
  --precision bf16 \
  --active-results-root "$HPCVAULT/results" \
  --conda-env "$NHR_CONDA_ENV"
```

Use `--dry-run` to print the exact `sbatch` command without submitting. Runs with valid `DONE` are skipped and printed.

### SLURM environment evidence and caveat

The current launchers are based on the latest working reference script `cifar_bias_variance_experiment/scripts/cifar100_bias_variance_run.sh`. They use:

```text
#SBATCH --clusters=alex
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=20:00:00
#SBATCH --export=NONE
module load python/3.12-base
conda activate <passed --conda-env or $NHR_CONDA_ENV>
```

The reference script uses `20:00:00`, not a verified 24-hour limit. Pass `--time 23:50:00` only after confirming the partition allows it. These SLURM scripts have not been validated on a live FAU NHR allocation from this workspace.

The launcher prints hostname, date, working directory, git commit, `nvidia-smi`, Python/PyTorch/torchvision/CUDA details, GPU name, SLURM variables, dataset, condition, seed, batch size, precision, output path, and split metadata hashes when available.

## Persistent results and node-local staging

- Active metrics/checkpoints are written directly to persistent storage (`--active-results-root`, `ACTIVE_RESULTS_ROOT`, or `$HPCVAULT`).
- `$TMPDIR` is used only for staged datasets, extracted archives, caches, and replaceable temporary files.
- If `data/archives/<dataset>.tar` exists, SLURM jobs extract only that dataset to `$TMPDIR` and use it read-only.
- If the archive is missing, the launcher uses the persistent processed dataset path and prints a warning.
- Optional `--archive-results-root` copies a completed run to a second location after `DONE`; archive failure does not invalidate the active result.

## Aggregation

Training jobs do not create combined plots. Aggregate one dataset manually:

```bash
python scripts/aggregate_results.py \
  --dataset oxford102 \
  --results-dir results \
  --require-complete
```

Useful filters:

```bash
python scripts/aggregate_results.py \
  --dataset oxford102 \
  --results-dir results \
  --batch-size 256 \
  --conditions no_sd sd_per_batch sd_per_sample dropout \
  --seeds 20917 565473 75025 \
  --allow-partial
```

Outputs go to `results/aggregate/<dataset>/`:

```text
summary.csv
curves_mean_std.csv
train_val_accuracy_mean_std.png
missing_runs.csv
```

`summary.csv` groups by pipeline, dataset, architecture, depth, batch size, and condition. It reports completed/expected seeds, mean, sample standard deviation (`ddof=1`, NaN for `n < 2`), best validation top-1/loss/epoch, final test top-1/top-5/loss, training time, and samples/s. The main reported score is **test accuracy of the best-validation checkpoint**, not maximum validation accuracy.

`--require-complete` fails if expected runs are missing or completed seed sets differ. `--allow-partial` writes incomplete groups explicitly.

## Bias-variance experiment

The CIFAR bias-variance pipeline remains separate and does not block Priority-1 accuracy reruns. It is not mixed with the bottleneck pipeline and is not launched automatically by main CIFAR training. It now has a module entry point with package-relative imports:

```bash
python -m cifar_bias_variance_experiment.run_experiment \
  --depth 110 \
  --epochs 300 \
  --batch-size 256 \
  --pL 0.5 \
  --data-dir data/processed/cifar100 \
  --split-dir data/splits/cifar100 \
  --out results/bias_variance/cifar100/resnet110 \
  --seeds 129143 363801 548357 731905 902111 \
  --conditions no_sd sd_per_sample \
  --precision fp32 \
  --eval-every 1 \
  --gradient-log-every 100
```

Default scientific comparison is `no_sd` vs `sd_per_sample`. Fewer than five seeds are allowed for smoke tests, but `config.json` and `seeds.json` mark such runs as not final. Explicit extended conditions are accepted:

```bash
python -m cifar_bias_variance_experiment.run_experiment \
  --conditions no_sd sd_per_batch sd_per_sample dropout \
  --seeds 129143 363801 548357 731905 902111
```

The bias-variance DataLoader uses the prepared CIFAR split: official train is divided into 45,000 train / 5,000 validation, and the official test set is not used for validation or probability analysis. Existing analysis math is preserved: mean Brier score, bias-squared proxy, prediction variance, numerical residual, ensemble accuracy, NLL, confidence, entropy, ECE, pairwise disagreement, symmetric KL, cosine distance, plus gradient CSVs when enabled.

Storage-efficient probability policy:

- default `--save-probs-every 0` saves validation probabilities for the best-validation epoch and final epoch;
- `--save-probs-every N` additionally saves periodic validation probabilities;
- `--skip-gradient-logging` disables gradient diagnostics;
- `--analysis-only` recomputes aggregate CSVs/plots from saved `.npz` files.

Checkpoint-selection modes are explicit and are never combined in one primary table:

- `--evaluation-mode final_epoch` (default): latest epoch common to every selected seed and condition;
- `--evaluation-mode fixed_common_epoch --analysis-epoch N`: explicitly selected common epoch;
- `--evaluation-mode per_seed_best`: each seed uses its own best-validation epoch and the output is labelled `per-seed-selected checkpoint analysis`.

The previous implementation selected the maximum available epoch separately for each condition. Complete 300-epoch runs normally made that the final epoch, but incomplete artifacts could silently use different epochs; the new default requires one common epoch.

When `--reuse-main-results-root results` is set (the default), the bias-variance runner tries to reuse compatible main CIFAR `DONE` runs by validating architecture, condition, seed, split-manifest hash, batch size, epoch count, optimizer/schedule, `pL`, precision, and compile setting. Compatible `best_model.pth` and `last_model.pth` are evaluated on the prepared validation split to create the required probability arrays. If compatibility fails, a `reuse_rejected.json` reason is written and the missing seed is trained by the bias-variance runner.

## Local validation commands

```bash
python scripts/prepare_datasets.py --dry-run --dataset cifar100
python scripts/prepare_datasets.py --dataset all
python scripts/verify_prepared_dataset.py --dataset google4 --data-root data/processed/google4 --split-dir data/splits/google4
python -m cifar_model.train --smoke-test
python -m bottleneck_resnet_model.train --smoke-test
python scripts/aggregate_results.py --dataset oxford102 --results-dir results --allow-partial
```

Commands that require real datasets or SLURM were not validated on FAU NHR from this workspace.

## Reproducibility notes and limitations

- Split RNG and training RNG are separate.
- Training seed covers Python, NumPy, PyTorch CPU/CUDA, DataLoader generator/workers, stochastic-depth masks, and dropout masks.
- Data ordering uses a dedicated DataLoader generator so it is not coupled to random numbers consumed by stochastic depth or dropout.
- `performance-mode` may enable cuDNN benchmark and is not bitwise deterministic.
- `deterministic` mode is for debugging and can be slower.
- `torch.compile` is off by default and should stay off for final thesis runs unless explicitly reapproved.
- The live FAU NHR wall-time limit must be verified; the repository reference script proves only a `20:00:00` working setting.
