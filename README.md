# A Study of “Stochastic Depth” for Regularizing Residual Convolutional Neural Networks

This repository contains the code used for the bachelor thesis **A Study of “Stochastic Depth” for Regularizing Residual Convolutional Neural Networks**. The experiments compare a residual-network baseline, batch-level stochastic depth, sample-level stochastic depth, and residual Dropout.

Prepared datasets and published experimental artifacts are available at:

- https://huggingface.co/datasets/hermanhugging/thesis_stochastic_depth

## Final thesis protocol

All final main experiments used one NVIDIA A40 GPU per SLURM task. Every combination of dataset, condition, and training seed was trained as a separate task.

| Dataset | Model | Input | Precision | Training seeds |
| --- | --- | ---: | --- | --- |
| CIFAR-100 | CIFAR-style full pre-activation ResNet-110 | 32 × 32 | FP32 | 20917, 723421, 901344 |
| Caltech-256 | full pre-activation ResNet-101 | 224 × 224 | BF16 autocast | 20917, 723421, 901344 |
| Google Scraped Image Dataset | full pre-activation ResNet-101 | 224 × 224 | BF16 autocast | 20917, 723421, 901344 |
| Oxford Flowers-102 | full pre-activation ResNet-101 | 224 × 224 | FP32 | 20917, 723421, 901344 |
| Stanford Dogs | full pre-activation ResNet-101 | 224 × 224 | FP32 | 20917, 723421, 901344 |

BF16 runs use CUDA autocasting without gradient scaling. FP32 runs do not use automatic mixed precision. Within each dataset, all four conditions use the same precision.

The common training configuration is:

- 300 epochs;
- batch size 256;
- cross-entropy loss;
- SGD with initial learning rate 0.1;
- momentum 0.9 with Nesterov momentum;
- weight decay `1e-4`;
- learning-rate reductions by a factor of 10 after epochs 150 and 225;
- final survival probability `pL = 0.5`;
- no early stopping;
- final test evaluation using the checkpoint selected by validation top-1 accuracy.

The runs published on Hugging Face record Python 3.12.12, PyTorch 2.10.0+cu130, torchvision 0.25.0+cu130, and CUDA 13.0.

## Environment setup

Use Python 3.12 and install the project dependencies with:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` pins the PyTorch and torchvision CUDA builds used for the published thesis runs. The exact run environment is also recorded in every published `run_config.json`.

## Compared conditions

| Condition | Implementation |
| --- | --- |
| `no_sd` | Baseline residual network. Every residual branch is evaluated. |
| `sd_per_batch` | One Bernoulli decision is sampled for the complete mini-batch at every residual block. When a block is dropped, its residual branch is not evaluated. |
| `sd_per_sample` | A Bernoulli mask of shape `(batch_size, 1, 1, 1)` is sampled at every residual block. The residual branch is evaluated for the complete mini-batch and then masked per sample. |
| `dropout` | Every residual branch is evaluated and `nn.Dropout` is applied to the residual output immediately before shortcut addition. |

For a network with `L` residual blocks, block `l` uses the one-based schedules

```text
survival_prob_l = 1 - (l / L) * (1 - pL)
drop_rate_l     =     (l / L) * (1 - pL)
```

During stochastic-depth training, surviving residual outputs are divided by their survival probability. At inference, every residual branch is active and no additional scaling is applied.

The CIFAR ResNet-110 contains 54 basic residual blocks. The ResNet-101 contains 33 bottleneck residual blocks. Both implementations use full pre-activation. When a projection shortcut is required, the `1 × 1` projection receives the same pre-activated tensor as the residual branch and does not contain an additional Batch Normalization layer. A final Batch Normalization and ReLU are applied before global average pooling.

## Repository structure

```text
.
├── configs/
│   └── datasets.yaml
├── scripts/
│   ├── prepare_datasets.py
│   ├── verify_prepared_dataset.py
│   ├── submit_experiment.py
│   ├── submit_cifar.sh
│   ├── submit_caltech.sh
│   ├── submit_google.sh
│   ├── submit_oxford.sh
│   ├── submit_stanford.sh
│   ├── aggregate_results.py
│   └── slurm/
│       ├── cifar_train.slurm
│       └── bottleneck_train.slurm
├── cifar_model/
├── bottleneck_resnet_model/
├── dropout/
├── cifar_bias_variance_experiment/
├── experiment_utils/
├── tests/
├── README.md
└── requirements.txt
```

The active training entry points are:

- `python -m cifar_model.train` for CIFAR-100 ResNet-110;
- `python -m bottleneck_resnet_model.train` for the four ResNet-101 datasets;
- `python -m cifar_bias_variance_experiment.run_experiment` for the separate CIFAR-100 bias–variance analysis.

Older standalone experiment runners inside the model and Dropout subdirectories are retained only as historical code. They were not used to produce the final thesis results.

## Dataset preparation

Dataset locations and preparation policies are defined in `configs/datasets.yaml`. Generated split metadata are stored under `data/splits/<dataset>/`, and prepared higher-resolution images are stored under `data/processed/<dataset>/`.

```bash
python scripts/prepare_datasets.py --dataset cifar100
python scripts/prepare_datasets.py --dataset all
```

All newly generated splits use split seed 42, independently of the training seeds.

| Dataset | Final experimental split | Split policy |
| --- | ---: | --- |
| CIFAR-100 | 45,000 / 5,000 / 10,000 | Deterministic class-balanced split of the official training set; official test set unchanged. |
| Caltech-256 | 20,839 / 4,510 / 4,414 | Clutter excluded; duplicate handling followed by a stratified 70/15/15 split. |
| Google Scraped Image Dataset | 27,298 / 3,413 / 3,412 | Source folders merged, class names normalized, duplicate handling followed by a stratified 80/10/10 split. |
| Oxford Flowers-102 | 6,551 / 818 / 819 | Train/validation/test membership supplied by the used Kaggle package was retained; one exact train/validation duplicate was removed from train and retained in validation. |
| Stanford Dogs | 10,802 / 1,198 / 8,580 | Official training set split approximately 90/10; official test set retained. |

The Oxford Flowers-102 package used in the experiments was:

- https://www.kaggle.com/datasets/yousefmohamed20/oxford-102-flower-dataset

For CIFAR-100, exact-image anomalies are diagnostic only and do not alter official samples or official train/test membership. For Stanford Dogs, the official test membership is also preserved.

### Preprocessing and augmentation

CIFAR-100 training uses random crop with padding 4 and random horizontal flip. Validation and test use no random augmentation. All CIFAR splits use normalization

```text
mean = (0.5071, 0.4867, 0.4408)
std  = (0.2675, 0.2565, 0.2761)
```

The four higher-resolution datasets are deterministically converted to RGB, resized with bilinear interpolation so that the shorter side is 224 pixels, and center-cropped to `224 × 224`. Online training augmentation consists of random rotation, horizontal flip, and color jitter. Dataset-specific normalization statistics are calculated from the final training split only and are also used for validation and test.

Prepared datasets can be checked with:

```bash
python scripts/verify_prepared_dataset.py \
  --dataset google4 \
  --data-root data/processed/google4 \
  --split-dir data/splits/google4 \
  --verify-hashes
```

## Running the main experiments

The convenience launchers submit all four conditions. Passing the three seeds below reproduces the seed set used in the thesis.

```bash
bash scripts/submit_cifar.sh 20917 723421 901344
bash scripts/submit_caltech.sh 20917 723421 901344
bash scripts/submit_google.sh 20917 723421 901344
bash scripts/submit_oxford.sh 20917 723421 901344
bash scripts/submit_stanford.sh 20917 723421 901344
```

The common SLURM templates request one A40 GPU:

```text
#SBATCH --clusters=alex
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
```

One CIFAR run can also be started directly:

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

One ResNet-101 run can be started directly as follows; use `bf16` for Caltech-256 and Google-4, and `fp32` for Oxford Flowers-102 and Stanford Dogs.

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

## Checkpoints and outputs

Each main run writes a separate directory containing:

```text
metrics.csv
run_config.json
status.json
best_model.pth
last_model.pth
DONE
```

`best_model.pth` is selected by validation top-1 accuracy, with lower validation loss and then the earlier epoch used as tie-breakers. After training, the selected checkpoint is evaluated once on the test split. The test split is not used for checkpoint selection.

Main output directories follow this layout:

```text
results/cifar/cifar100/resnet110/batch_256/<condition>/seed_<seed>/
results/bottleneck/<dataset>/resnet101/batch_256/<condition>/seed_<seed>/
results/aggregate/<dataset>/
```

Aggregate a completed dataset with:

```bash
python scripts/aggregate_results.py \
  --dataset oxford102 \
  --results-dir results \
  --require-complete
```

The principal reported accuracy is the test accuracy of the best-validation checkpoint. Standard deviations across the three runs are sample standard deviations (`ddof=1`).

## Separate CIFAR-100 bias–variance experiment

The diagnostic experiment uses the same CIFAR-100 ResNet-110 architecture, 45,000/5,000 split, optimizer, schedule, batch size, precision, and survival-probability schedule as the main CIFAR experiment. It compares `no_sd` and `sd_per_sample` over five independent runs. The official CIFAR-100 test set is not used in this analysis.

```bash
python -m cifar_bias_variance_experiment.run_experiment \
  --depth 110 \
  --epochs 300 \
  --batch-size 256 \
  --pL 0.5 \
  --data-dir data/processed/cifar100 \
  --split-dir data/splits/cifar100 \
  --out results/bias_variance/cifar100/resnet110/batch_256/fp32/pL_0.5 \
  --seeds 129143 363801 548357 111111 222222 \
  --conditions no_sd sd_per_sample \
  --precision fp32 \
  --eval-every 1 \
  --save-probs-every 0 \
  --gradient-log-every 100 \
  --prob-dtype float16 \
  --num-workers 16 \
  --evaluation-mode final_epoch \
  --disable-compile
```

The seed set is the same as the one reported in the thesis: 111111, 129143, 222222, 363801, and 548357. Its order on the command line has no effect on the definition of the experiment.

Further details are provided in `cifar_bias_variance_experiment/README.md`.

## Tests

The repository contains unit and smoke tests for model construction, stochastic-depth schedules, dataset splits, checkpoint handling, and aggregation:

```bash
pytest -q
```

Tests that require the complete datasets, CUDA, or the FAU SLURM environment must be run in the corresponding environment.
