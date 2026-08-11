# Residual-Dropout Experiments

The `dropout/` folder contains companion experiments for the stochastic-depth
study. These experiments keep the same CIFAR-sized and bottleneck ResNet
training pipelines, but replace stochastic depth with **residual dropout**.

Residual dropout means that every residual branch is still evaluated. The branch
output is passed through `torch.nn.Dropout` immediately before it is added to the
shortcut path:

```text
output = shortcut(x) + dropout(residual_branch(x))
```

This makes the dropout runs useful as a regularization baseline, not as a
computation-skipping method. Unlike the per-batch stochastic-depth variant, a
dropped activation in these models does not skip convolutional work.

## Drop-rate schedule

The dropout models reuse the `pL` argument from the stochastic-depth experiments
as a final survival-probability analog. The maximum dropout rate is `1 - pL`.
For residual block `l` in a network with `L` residual blocks, the complementary schedules are:

```text
survival_prob_l = 1 - (l / L) * (1 - pL)
drop_rate_l = (l / L) * (1 - pL)
```

Here `l` is one-based from `1` to `L`; zero-based Python code uses `l = block_index + 1`. The conceptual input `H_0` has survival probability `1.0`. The first residual block has dropout rate `(1 / L) * (1 - pL)`, and the last residual block has dropout rate exactly `1 - pL`.

## Folder layout

```text
dropout/
├── README.md
├── cifar_dropout/
│   ├── run_cifar_dropout_experiment.py      # CIFAR-100 dropout entry point
│   ├── resnet_cifar_dropout_model.py        # CIFAR pre-activation ResNet with residual dropout
│   ├── train_cifar.py                       # CIFAR training loop copied from the SD pipeline
│   ├── data_loader.py                       # CIFAR-100 transforms and DataLoaders
│   ├── utils.py                             # CIFAR optimizer, scheduler, plotting, and seeding
│   └── scripts/
│       └── cifar100_dropout_run.sh          # SLURM launcher for CIFAR-100 dropout
└── bottleneck_dropout/
    ├── run_bottleneck_dropout_experiment.py # Folder-dataset dropout entry point
    ├── resnet_bottleneck_dropout_model.py   # ResNet-50/101 bottleneck model with residual dropout
    ├── train_bottleneck.py                  # Bottleneck training loop copied from the SD pipeline
    ├── data_loader.py                       # ImageFolder-based dataset loading
    ├── utils.py                             # Bottleneck optimizer, scheduler, plotting, and seeding
    └── scripts/
        ├── caltech256_dropout_run.sh
        ├── google4_dropout_run.sh
        ├── oxford102_dropout_run.sh
        └── stanford120_dropout_run.sh
```

## CIFAR-100 dropout experiment

The CIFAR pipeline expects an existing local CIFAR-100 directory readable by
`torchvision.datasets.CIFAR100`. It does not download data during training.

Example:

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

Important arguments:

| Argument | Meaning |
| --- | --- |
| `--depth` | CIFAR ResNet depth. It must satisfy `(depth - 2) % 6 == 0`; common values are `20`, `32`, `44`, `56`, and `110`. |
| `--pL` | Final survival-probability analog. The largest dropout rate is `1 - pL`. |
| `--seeds` | Comma-separated explicit seeds. Use the same seeds as the stochastic-depth runs for paired comparisons. |
| `--num-seeds` | Generate this many random seeds when `--seeds` is not provided. |
| `--data-dir` | Directory containing the CIFAR-100 files. |
| `--out` | Output directory for histories, checkpoints, timing summaries, and plots. |

If neither `--seeds` nor `--num-seeds` is provided, the CIFAR dropout entry point
uses the fixed default seeds `129143`, `363801`, and `548357`.

## Bottleneck dropout experiment

The bottleneck pipeline supports ResNet-50 and ResNet-101 on folder-structured
image datasets. The dataset root must contain `train/` and `valid/`
subdirectories in `torchvision.datasets.ImageFolder` format:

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

Important arguments:

| Argument | Meaning |
| --- | --- |
| `--depth` | Bottleneck ResNet depth: `50` or `101`. |
| `--pL` | Final survival-probability analog. The largest dropout rate is `1 - pL`. |
| `--lr` | Initial SGD learning rate. It decays at 50% and 75% of the schedule. |
| `--seeds` | Comma-separated explicit seeds. |
| `--num-seeds` | Number of random seeds to generate when `--seeds` is not provided. |
| `--data-dir` | Dataset root containing `train/` and `valid/`. |
| `--out` | Output directory for histories, checkpoints, timing summaries, and plots. |

## Generated outputs

Each dropout entry point trains one condition per seed and writes results under
`<out>/<seed>/`.

Typical CIFAR-100 layout:

```text
results/cifar100_dropout/
└── 129143/
    ├── dropout/
    │   └── seed_129143/
    │       ├── timing_history.csv
    │       └── model.pth
    ├── cifar100_training_comparison.png
    ├── cifar100_training_comparison.pdf
    ├── timing_summary.csv
    └── timing_results.txt
```

Typical bottleneck layout:

```text
results/dataset_dropout/
└── 129143/
    ├── dropout/
    │   ├── resnet_101_timing_history.csv
    │   └── resnet_101_dropout_epoch_200.pth
    ├── training_comparison.png
    ├── training_comparison.pdf
    ├── timing_summary.csv
    └── timing_results.txt
```

The generated figures contain a single `Dropout` curve and a timing panel. They
use the same plotting utilities and column names as the stochastic-depth runs,
so the CSV files can be merged externally for thesis tables or combined plots.

## Relationship to the stochastic-depth code

The dropout entry points intentionally reuse copied training loops from the
original CIFAR and bottleneck pipelines. Compatibility aliases map the dropout
model classes to the names expected by those loops:

- `ResNetCIFAR = ResNetCIFARDropout`
- `BottleneckModelConfig = BottleneckDropoutModelConfig`
- `ResNetBottleneck = ResNetBottleneckDropout`

This keeps the optimizer, scheduler, metrics, checkpointing, mixed-precision
behavior, and plotting behavior aligned with the stochastic-depth experiments.
Only the model regularization mechanism changes.

## SLURM launchers

Cluster launchers are provided in each `scripts/` directory:

```bash
# From dropout/cifar_dropout/scripts
sbatch cifar100_dropout_run.sh

# From dropout/bottleneck_dropout/scripts
sbatch caltech256_dropout_run.sh
sbatch google4_dropout_run.sh
sbatch oxford102_dropout_run.sh
sbatch stanford120_dropout_run.sh
```

The current SLURM scripts resolve `PROJECT_DIR` from `SLURM_SUBMIT_DIR/..`.
Submit them from their own `scripts/` directory so that the parent directory is
the corresponding experiment folder (`dropout/cifar_dropout` or
`dropout/bottleneck_dropout`). The scripts extract pre-downloaded archives to
`$TMPDIR`, run training there, and copy results back to persistent storage.

## Reporting notes

- Residual dropout is a regularization baseline, not a wall-clock acceleration
  method.
- Every residual branch is evaluated for every batch and every sample.
- Use the same seeds, depths, epochs, batch sizes, and learning-rate schedules as
  the stochastic-depth runs when making paired comparisons.
- With `pL = 0.5`, the last residual block has dropout rate `0.5`.
- cuDNN benchmarking remains enabled, so exact bitwise determinism is not
  guaranteed even though seeds are set for initialization and data ordering.
