# CIFAR-100 Bias-Variance and Gradient-Flow Experiment

This folder is a self-contained copy and extension of the original `cifar_model/` code. It compares independently trained CIFAR-100 PreAct ResNets across seeds to test whether stochastic depth improves validation performance mainly by reducing prediction variance.

The current entry point is `python -m cifar_bias_variance_experiment.run_experiment` from the repository root. It uses the prepared 45,000/5,000 CIFAR train/validation split; the official test set is not used for this validation-probability analysis.

The default comparison is:

1. **No SD**: baseline PreAct ResNet with `stochastic_depth_mode="none"`.
2. **SD per sample**: PreAct ResNet with sample-wise stochastic depth and final survival probability `--pL`.

`sd_per_batch` remains available as an optional condition, but it is not part of the default run because this experiment focuses on statistical bias-variance analysis rather than wall-clock skipping.

## What is measured

For each condition, the script trains multiple independent models with different seeds and aggregates saved validation-set probabilities. By default it keeps only the current best-validation and final-epoch arrays; `--save-probs-every N` additionally retains periodic epochs needed to reproduce full historical curves.

Given probability predictions `p_k(x_i)` from seed/model `k` and one-hot label `y_i`, the Brier decomposition is:

```text
mean_p(x_i) = (1/K) sum_k p_k(x_i)

brier      = mean_{k,i} ||p_k(x_i) - y_i||^2
bias2_proxy = mean_i   ||mean_p(x_i) - y_i||^2
variance   = mean_{k,i} ||p_k(x_i) - mean_p(x_i)||^2
residual   = brier - bias2_proxy - variance
```

The residual should be numerically close to zero.

The analysis also reports validation accuracy, ensemble accuracy, ensemble gain, NLL, confidence, entropy, ECE, pairwise vote disagreement, pairwise symmetric KL divergence, and pairwise cosine distance.

## Why Brier score instead of accuracy?

Accuracy is a discontinuous 0/1 metric and does not decompose cleanly into bias and variance terms for probability predictions. The Brier score is a squared-error risk on probability vectors, so the empirical decomposition into the squared error of the mean prediction plus prediction variance follows the standard squared-loss identity. This makes it suitable for testing whether stochastic depth changes the variance component of predictive risk.

## Quick test

This command is intended to check wiring, file outputs, aggregation, plots, and gradient logging. It is not scientifically meaningful.

```bash
cd cifar_bias_variance_experiment
python run_bias_variance_experiment.py \
  --depth 20 \
  --epochs 2 \
  --batch 128 \
  --pL 0.5 \
  --data-dir /path/to/cifar-100-root \
  --out results/debug_bias_variance \
  --seeds 1,2 \
  --eval-every 1 \
  --save-probs-every 1 \
  --gradient-log-every 10 \
  --disable-compile
```

## Full CIFAR-100 ResNet-110 run

Use at least 5 seeds, and ideally 10 seeds, for the final bias-variance comparison.

```bash
cd cifar_bias_variance_experiment
python run_bias_variance_experiment.py \
  --depth 110 \
  --epochs 300 \
  --batch 512 \
  --pL 0.5 \
  --data-dir /path/to/cifar-100-root \
  --out results/cifar100_resnet110_bias_variance \
  --seeds 129143,363801,548357,111111,222222,333333,444444,555555,666666,777777 \
  --eval-every 1 \
  --save-probs-every 1 \
  --gradient-log-every 100 \
  --conditions no_sd,sd_per_sample \
  --disable-compile
```

## Analysis-only mode

If training has already produced prediction files, recompute CSVs and plots with:

```bash
python run_bias_variance_experiment.py \
  --out results/cifar100_resnet110_bias_variance \
  --conditions no_sd,sd_per_sample \
  --analysis-only
```

## Expected output files

```text
results/.../
  config.json
  seeds.json
  outputs/
    histories/<condition>/seed_<seed>/history.csv
    predictions/<condition>/seed_<seed>/epoch_001_probs.npz
    checkpoints/<condition>/seed_<seed>/model.pth
    training_runs_summary.csv
  aggregate/
    bias_variance_by_epoch.csv
    final_bias_variance_summary.csv
    ensemble_metrics_by_epoch.csv
    disagreement_by_epoch.csv
  gradient_logs/<condition>/seed_<seed>/
    gradient_summary.csv
    gradient_by_block.csv
  plots/
    val_accuracy_by_epoch.png/.pdf
    val_loss_by_epoch.png/.pdf
    brier_bias_variance_by_epoch.png/.pdf
    variance_comparison_by_epoch.png/.pdf
    bias2_comparison_by_epoch.png/.pdf
    ensemble_gain_by_epoch.png/.pdf
    final_bias_variance_barplot.png/.pdf
    pairwise_disagreement_by_epoch.png/.pdf
    calibration_ece_by_epoch.png/.pdf
    gradient_profile_final.png/.pdf
    gradient_profile_selected_epochs.png/.pdf
    early_to_late_grad_ratio_by_epoch.png/.pdf
```

## Disk-space warning

Saving CIFAR-100 validation probabilities every epoch can use significant disk space, especially with many seeds and long runs. The default saved dtype is `float16` to reduce storage. Increase `--save-probs-every` if disk space is limited, or use `--analysis-only` later to recompute aggregate CSVs and plots from existing `.npz` files.

## Notes on gradient logging and `torch.compile`

Gradient-flow diagnostics use backward hooks on residual blocks. These hooks can be fragile under `torch.compile`, so compilation is disabled by default when gradient logging is enabled. Use `--skip-gradient-logging` for faster training, or `--compile-with-gradient-logging` only if you explicitly want to try hooks with compiled models.
