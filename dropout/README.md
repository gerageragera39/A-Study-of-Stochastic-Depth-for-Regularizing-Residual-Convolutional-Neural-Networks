# Residual-Dropout Baseline

The `dropout/` directory contains the residual-Dropout models used as one of the four conditions in the thesis experiments. The final Dropout runs were executed through the same main training pipelines as the baseline and stochastic-depth conditions:

- `cifar_model.model_factory` and `python -m cifar_model.train` for CIFAR-100;
- `bottleneck_resnet_model.model_factory` and `python -m bottleneck_resnet_model.train` for the four ResNet-101 datasets.

The older standalone Dropout runners and SLURM launchers in this directory were not used for the final thesis results.

## Definition

Residual Dropout evaluates the complete residual branch and applies `torch.nn.Dropout` immediately before shortcut addition:

```text
output = shortcut(x) + dropout(residual_branch(x))
```

It is included as a regularization baseline. Unlike batch-level stochastic depth, it does not skip the convolutional work of a residual branch.

For block `l` in a network with `L` residual blocks, the Dropout rate is complementary to the stochastic-depth survival schedule:

```text
survival_prob_l = 1 - (l / L) * (1 - pL)
drop_rate_l     =     (l / L) * (1 - pL)
```

The block index is one-based. With `pL = 0.5`, the first residual block has Dropout rate `(1 / L) Г— 0.5`, and the final residual block has Dropout rate 0.5.

## Architecture

The final experiments use:

- a CIFAR-style full pre-activation ResNet-110 with 54 basic blocks for CIFAR-100;
- a full pre-activation ResNet-101 with 33 bottleneck blocks for Caltech-256, Google-4, Oxford Flowers-102, and Stanford Dogs.

The Dropout condition has the same trainable parameters, initial seed-specific weights, optimizer, schedule, preprocessing, checkpoint logic, and evaluation protocol as the other conditions within the corresponding main pipeline. Only the residual-branch regularization mechanism changes.

## Final training configuration

| Dataset | Precision | Seeds |
| --- | --- | --- |
| CIFAR-100 | FP32 | 20917, 723421, 901344 |
| Caltech-256 | BF16 autocast | 20917, 723421, 901344 |
| Google Scraped Image Dataset | BF16 autocast | 20917, 723421, 901344 |
| Oxford Flowers-102 | FP32 | 20917, 723421, 901344 |
| Stanford Dogs | FP32 | 20917, 723421, 901344 |

All runs used one NVIDIA A40 GPU, batch size 256, 300 epochs, SGD with learning rate 0.1, momentum 0.9, Nesterov momentum, weight decay `1e-4`, and learning-rate reductions after epochs 150 and 225.

## Running the final Dropout condition

One CIFAR-100 Dropout run:

```bash
python -m cifar_model.train \
  --dataset cifar100 \
  --condition dropout \
  --epochs 300 \
  --batch-size 256 \
  --seed 20917 \
  --pL 0.5 \
  --precision fp32 \
  --data-dir data/processed/cifar100 \
  --split-dir data/splits/cifar100 \
  --output-dir results/cifar/cifar100/resnet110/batch_256/dropout/seed_20917
```

One Caltech-256 Dropout run:

```bash
python -m bottleneck_resnet_model.train \
  --dataset caltech256 \
  --condition dropout \
  --epochs 300 \
  --batch-size 256 \
  --seed 20917 \
  --pL 0.5 \
  --precision bf16 \
  --data-root data/processed/caltech256 \
  --output-dir results/bottleneck/caltech256/resnet101/batch_256/dropout/seed_20917
```

The convenience dataset launchers submit all four conditions, including Dropout:

```bash
bash scripts/submit_cifar.sh 20917 723421 901344
bash scripts/submit_caltech.sh 20917 723421 901344
bash scripts/submit_google.sh 20917 723421 901344
bash scripts/submit_oxford.sh 20917 723421 901344
bash scripts/submit_stanford.sh 20917 723421 901344
```

## Active model files

```text
dropout/
в”њв”Ђв”Ђ cifar_dropout/
в”‚   в””в”Ђв”Ђ resnet_cifar_dropout_model.py
в””в”Ђв”Ђ bottleneck_dropout/
    в””в”Ђв”Ђ resnet_bottleneck_dropout_model.py
```

These model implementations are constructed by the main model factories. Historical standalone training files may remain in the same directories, but they are not the entry points for the published thesis results.

## Outputs

The Dropout runs use the same result layout as the other main conditions:

```text
results/cifar/cifar100/resnet110/batch_256/dropout/seed_<seed>/
results/bottleneck/<dataset>/resnet101/batch_256/dropout/seed_<seed>/
```

Each completed run contains `metrics.csv`, `run_config.json`, `status.json`, `best_model.pth`, `last_model.pth`, and `DONE`. The best checkpoint is selected using validation performance and is evaluated once on the test split after training.