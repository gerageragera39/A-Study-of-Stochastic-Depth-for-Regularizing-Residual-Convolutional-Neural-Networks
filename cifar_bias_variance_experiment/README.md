# CIFAR-100 BiasвЂ“Variance and Gradient-Flow Experiment

This directory contains the separate diagnostic experiment reported in the thesis. It compares independently trained CIFAR-100 ResNet-110 models under two conditions:

1. `no_sd`: the baseline full pre-activation ResNet-110;
2. `sd_per_sample`: the same architecture with sample-level stochastic depth.

The experiment uses the same architecture, optimizer, learning-rate schedule, data split, numerical precision, batch size, and survival-probability schedule as the main CIFAR-100 experiment. It is not a test-set evaluation: all probability-based analyses use the fixed validation split only.

## Final configuration

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-100 |
| Architecture | CIFAR-style full pre-activation ResNet-110 |
| Residual blocks | 54 basic blocks |
| Conditions | `no_sd`, `sd_per_sample` |
| Train/validation split | 45,000 / 5,000 from the official training set |
| Official test set | Not used |
| Seeds | 111111, 129143, 222222, 363801, 548357 |
| Epochs | 300 |
| Batch size | 256 |
| Precision | FP32 without AMP |
| GPU | NVIDIA A40 |
| Optimizer | SGD, learning rate 0.1, momentum 0.9, Nesterov, weight decay `1e-4` |
| LR schedule | Multiply by 0.1 after epochs 150 and 225 |
| Final survival probability | `pL = 0.5` |
| Primary analysis checkpoint | Final epoch, common to every condition and seed |
| Saved probability dtype | float16 |
| Probability policy | Best-validation and final epoch (`save_probs_every = 0`) |
| Gradient logging interval | Every 100 training batches |
| `torch.compile` | Disabled |

The sample-level stochastic-depth residual branch is evaluated for the whole mini-batch. During training, a Bernoulli mask with shape `(batch_size, 1, 1, 1)` is applied to the residual output after division by the block's survival probability. All residual branches are active at inference.

## Full experiment command

Run this command from the repository root:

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

The order of the five seeds does not affect the experiment. The command order above matches the published `config.json`; the thesis lists the same seed set in ascending order.

## Brier decomposition

Let `p_k(x_i)` be the probability vector predicted for validation example `i` by independently trained model `k`, and let `y_i` be the one-hot target. The reported finite-ensemble decomposition is

```text
mean_p(x_i)  = (1/K) sum_k p_k(x_i)
brier        = mean_{k,i} ||p_k(x_i) - y_i||^2
bias2_proxy  = mean_i ||mean_p(x_i) - y_i||^2
variance     = mean_{k,i} ||p_k(x_i) - mean_p(x_i)||^2
residual     = brier - bias2_proxy - variance
```

The residual is expected to be numerically close to zero. This is a finite-ensemble squared-loss identity and the `bias2_proxy` term is not an estimate of population-level statistical bias.

The experiment also records validation accuracy, NLL, confidence, entropy, ECE, ensemble accuracy, ensemble gain, pairwise vote disagreement, symmetric KL divergence, cosine distance, and gradient-flow diagnostics.

## Published final-epoch results

| Condition | Mean validation accuracy | Brier score | Bias-squared proxy | Variance |
| --- | ---: | ---: | ---: | ---: |
| No SD | 0.70740 | 0.467474 | 0.329887 | 0.137587 |
| SD per sample | 0.73964 | 0.384282 | 0.308449 | 0.075833 |

The descriptive correlations between validation accuracy and negative Brier score reported in the thesis are:

| Analysis | Pearson | Spearman |
| --- | ---: | ---: |
| Final epoch | 0.996 | 0.939 |
| Epoch-demeaned | 0.896 | 0.933 |
| Mean within-run trajectory | 0.985 | 0.879 |

These correlations are descriptive and do not establish causality.

Published artifacts are available under:

- https://huggingface.co/datasets/hermanhugging/thesis_stochastic_depth/tree/main/results/bias_variance/cifar100/resnet110/batch_256/fp32/pL_0.5

## Output structure

```text
results/bias_variance/cifar100/resnet110/batch_256/fp32/pL_0.5/
в”њв”Ђв”Ђ config.json
в”њв”Ђв”Ђ seeds.json
в”њв”Ђв”Ђ outputs/
в”‚   в”њв”Ђв”Ђ histories/<condition>/seed_<seed>/history.csv
в”‚   в”њв”Ђв”Ђ predictions/<condition>/seed_<seed>/
в”‚   в”‚   в”њв”Ђв”Ђ checkpoint_selection.json
в”‚   в”‚   в”њв”Ђв”Ђ epoch_<best>_probs.npz
в”‚   в”‚   в””в”Ђв”Ђ epoch_300_probs.npz
в”‚   в”њв”Ђв”Ђ checkpoints/<condition>/seed_<seed>/model.pth
в”‚   в””в”Ђв”Ђ training_runs_summary.csv
в”њв”Ђв”Ђ aggregate/
в”‚   в”њв”Ђв”Ђ bias_variance_by_epoch.csv
в”‚   в”њв”Ђв”Ђ final_bias_variance_summary.csv
в”‚   в”њв”Ђв”Ђ ensemble_metrics_by_epoch.csv
в”‚   в””в”Ђв”Ђ disagreement_by_epoch.csv
в”њв”Ђв”Ђ gradient_logs/<condition>/seed_<seed>/
в”‚   в”њв”Ђв”Ђ gradient_summary.csv
в”‚   в””в”Ђв”Ђ gradient_by_block.csv
в””в”Ђв”Ђ plots/
```

With `--save-probs-every 0`, the final experiment retains validation probabilities only for the best-validation checkpoint and epoch 300. Saving probabilities every epoch is not required for the reported final-epoch decomposition because each `history.csv` already contains the epoch-level scalar validation metrics.

## Analysis-only mode

To regenerate the aggregate outputs and plots from existing prediction files, use the same final configuration and add `--analysis-only`:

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
  --evaluation-mode final_epoch \
  --analysis-only
```

## Smoke test

The following command checks the training and analysis wiring but is not a scientific experiment:

```bash
python -m cifar_bias_variance_experiment.run_experiment \
  --depth 20 \
  --epochs 2 \
  --batch-size 128 \
  --pL 0.5 \
  --data-dir data/processed/cifar100 \
  --split-dir data/splits/cifar100 \
  --out results/debug_bias_variance \
  --seeds 1 2 \
  --conditions no_sd sd_per_sample \
  --precision fp32 \
  --eval-every 1 \
  --save-probs-every 1 \
  --gradient-log-every 10 \
  --disable-compile
```

Fewer than five seeds are accepted for smoke tests but are not treated as the final biasвЂ“variance experiment.

## Gradient logging and compilation

Gradient diagnostics use backward hooks on residual blocks. `torch.compile` is disabled in the final experiment to keep these hooks reliable. The final protocol uses `--gradient-log-every 100`; `--skip-gradient-logging` is available only for technical runs that do not need the thesis diagnostics.