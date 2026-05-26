# ResNet Stochastic-Depth Training Comparison

This repository contains the experimental code for a thesis-oriented comparison of ResNet image-classification training under three regimes:

1. **No stochastic depth**: a deterministic ResNet baseline in which every residual block is evaluated.
2. **Stochastic depth per batch**: one Bernoulli decision is sampled per residual block and per mini-batch. If a block is dropped, only the shortcut is returned and the residual branch is not evaluated. This variant is designed to measure possible wall-clock acceleration from actual computation skipping.
3. **Stochastic depth per sample**: one Bernoulli decision is sampled per residual block and per image in the mini-batch. The residual branch is fully evaluated and its output is then multiplied by a sample-wise mask. This variant implements sample-wise stochastic depth without residual-computation skipping.

The `dropout/` folder adds a companion residual-dropout baseline for the same
architectural families. In those runs every residual branch is evaluated and
`nn.Dropout` is applied to the residual output immediately before shortcut
addition. See [`dropout/README.md`](dropout/README.md) for the full dropout
documentation.

All code comments, console messages, generated reports, and documentation are written in English. Each stochastic-depth experiment entry point trains all three variants in one invocation and produces metric histories, model checkpoints, timing summaries, and comparison plots with three experimental curves.

## Repository structure

```text
SDCODE/
├── README.md
├── requirements.txt
├── cifar_model/
│   ├── run_cifar_experiment.py          # CIFAR-100 entry point: runs all three variants
│   ├── resnet_cifar_model.py            # CIFAR pre-activation ResNet and stochastic-depth blocks
│   ├── train_cifar.py                   # Shared CIFAR-100 training loop
│   ├── data_loader.py                   # CIFAR-100 transforms and DataLoaders
│   ├── utils.py                         # Optimization, scheduling, plotting, and seeding utilities
│   └── scripts/
│       └── cifar100_run.sh              # SLURM launcher for CIFAR-100
├── bottleneck_resnet_model/
│   ├── run_bottleneck_experiment.py     # Folder-dataset entry point: runs all three variants
│   ├── resnet_bottleneck_model.py       # ResNet-50/101 bottleneck model and stochastic-depth blocks
│   ├── train_bottleneck.py              # Shared bottleneck ResNet training loop
│   ├── data_loader.py                   # ImageFolder-based dataset loading
│   ├── utils.py                         # Optimization, scheduling, plotting, and seeding utilities
│   └── scripts/
│       ├── caltech256_run.sh
│       ├── google4_run.sh
│       ├── oxford102_run.sh
│       ├── places365_run.sh
│       └── stanford120_run.sh
└── dropout/
    ├── README.md                        # Residual-dropout experiment documentation
    ├── cifar_dropout/
    │   ├── run_cifar_dropout_experiment.py
    │   ├── resnet_cifar_dropout_model.py
    │   ├── train_cifar.py
    │   ├── data_loader.py
    │   ├── utils.py
    │   └── scripts/
    │       └── cifar100_dropout_run.sh
    └── bottleneck_dropout/
        ├── run_bottleneck_dropout_experiment.py
        ├── resnet_bottleneck_dropout_model.py
        ├── train_bottleneck.py
        ├── data_loader.py
        ├── utils.py
        └── scripts/
            ├── caltech256_dropout_run.sh
            ├── google4_dropout_run.sh
            ├── oxford102_dropout_run.sh
            └── stanford120_dropout_run.sh
```

The top-level folders separate the two architectural families used in the experiments:

- `cifar_model/` contains the CIFAR-sized ResNet implementation.
- `bottleneck_resnet_model/` contains the high-resolution bottleneck ResNet implementation for folder-structured datasets.
- `dropout/` contains residual-dropout companion experiments for both architectural families.

## Experimental design

For a fixed seed, architecture, dataset, optimizer, batch size, and learning-rate schedule, each entry point trains the following conditions sequentially:

| Label in plots | Internal mode | Computational behavior |
| --- | --- | --- |
| `No SD` | `none` | All residual branches are evaluated. |
| `SD per batch` | `per_batch` | A dropped block skips residual-branch computation for the entire mini-batch. |
| `SD per sample` | `per_sample` | Residual branches are evaluated and then masked independently for each sample. |

When stochastic depth is enabled, survival probabilities are assigned linearly across residual blocks. The first residual block has survival probability 1.0 and the final residual block has probability `pL`.

The residual-dropout companion code in `dropout/` trains a single `Dropout`
condition per invocation. It uses the same `pL` argument as a survival-probability
analog and sets the final residual block dropout rate to `1 - pL`.

## Requirements

```bash
pip install -r requirements.txt
```

For GPU experiments, install the PyTorch build matching the CUDA version of the target system.

## Running CIFAR-100 experiments

The CIFAR-100 script expects an existing local CIFAR-100 directory readable by `torchvision.datasets.CIFAR100`. It deliberately does not download data during training.

Example:

```bash
cd cifar_model
python run_cifar_experiment.py \
  --depth 110 \
  --epochs 300 \
  --batch 512 \
  --pL 0.5 \
  --data-dir /path/to/cifar-100-root \
  --out results/cifar100 \
  --seeds 129143,363801,548357
```

If `--seeds` is not supplied, `cifar_model/run_cifar_experiment.py` uses the fixed default seeds `129143`, `363801`, and `548357`. Alternatively, use `--num-seeds N` to generate `N` random seeds.

The corresponding SLURM launcher is:

```bash
sbatch cifar_model/scripts/cifar100_run.sh
```

The launcher derives the Python project path from its own location, so it can be submitted from the repository root or from another working directory.

## Running bottleneck ResNet experiments on folder datasets

The bottleneck pipeline expects a dataset root with the following structure:

```text
dataset_root/
├── train/
│   ├── class_001/
│   └── ...
└── valid/
    ├── class_001/
    └── ...
```

Example:

```bash
cd bottleneck_resnet_model
python run_bottleneck_experiment.py \
  --depth 101 \
  --epochs 200 \
  --batch 256 \
  --pL 0.5 \
  --lr 0.1 \
  --data-dir /path/to/dataset_root \
  --out results/dataset_name \
  --num-seeds 3
```

Use `--depth 50` or `--depth 101` for the bottleneck architecture.

Dataset-specific SLURM launchers are located in `bottleneck_resnet_model/scripts/`:

```bash
sbatch bottleneck_resnet_model/scripts/caltech256_run.sh
sbatch bottleneck_resnet_model/scripts/google4_run.sh
sbatch bottleneck_resnet_model/scripts/oxford102_run.sh
sbatch bottleneck_resnet_model/scripts/places365_run.sh
sbatch bottleneck_resnet_model/scripts/stanford120_run.sh
```

Each launcher derives the Python project path from its own location and then calls `run_bottleneck_experiment.py`.

## Running residual-dropout companion experiments

The `dropout/` folder contains separate entry points for the residual-dropout
baseline. These scripts train only the `Dropout` condition, while preserving the
same model families, seed handling, metric columns, checkpoint format, and
plotting style used by the stochastic-depth pipelines.

CIFAR-100 example:

```bash
cd dropout/cifar_dropout
python run_cifar_dropout_experiment.py \
  --depth 110 \
  --epochs 300 \
  --batch 512 \
  --pL 0.5 \
  --data-dir /path/to/cifar-100-root \
  --out results/cifar100_dropout \
  --seeds 129143,363801,548357
```

Bottleneck example:

```bash
cd dropout/bottleneck_dropout
python run_bottleneck_dropout_experiment.py \
  --depth 101 \
  --epochs 200 \
  --batch 256 \
  --pL 0.5 \
  --lr 0.1 \
  --data-dir /path/to/dataset_root \
  --out results/dataset_dropout \
  --seeds 129143,363801,548357
```

Full documentation for the residual-dropout code, output layouts, and SLURM
launchers is in [`dropout/README.md`](dropout/README.md).

## Generated outputs

For each seed, the output directory contains one subdirectory per experimental condition and a seed-level comparison summary.

Typical CIFAR-100 layout:

```text
results/
└── 129143/
    ├── no_sd/seed_129143/
    │   ├── timing_history.csv
    │   └── model.pth
    ├── sd_per_batch/seed_129143/
    │   ├── timing_history.csv
    │   └── model.pth
    ├── sd_per_sample/seed_129143/
    │   ├── timing_history.csv
    │   └── model.pth
    ├── cifar100_training_comparison.png
    ├── cifar100_training_comparison.pdf
    ├── timing_summary.csv
    └── timing_results.txt
```

Typical bottleneck layout:

```text
results/
└── 10168/
    ├── no_sd/
    │   ├── resnet_101_timing_history.csv
    │   └── resnet_101_none_epoch_200.pth
    ├── sd_per_batch/
    ├── sd_per_sample/
    ├── training_comparison.png
    ├── training_comparison.pdf
    ├── timing_summary.csv
    └── timing_results.txt
```

The comparison figures contain:

- training and validation loss curves for all three variants;
- training and validation accuracy curves for all three variants;
- total training time bars with average batch-time annotations.

## Notes for academic reporting

- The per-batch variant is the only stochastic-depth implementation in this repository that avoids residual-branch computation when a block is dropped.
- The per-sample variant uses full residual computation followed by a Bernoulli mask, so it should be interpreted as an algorithmic stochastic-depth comparison rather than a computation-skipping acceleration method.
- The same training loop is used for all variants within each pipeline to reduce confounding implementation differences.
- `torch.backends.cudnn.benchmark` is enabled because practical wall-clock time is part of the measurement. This improves performance on fixed input sizes but can prevent strict bitwise determinism.
- The scripts save the exact seed list used for each run in the console logs and in the per-seed timing summaries.

## SLURM path behavior

All SLURM scripts compute:

```bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
```

Therefore, the Python entry point is resolved relative to the script file rather than relative to the directory from which `sbatch` is called.
