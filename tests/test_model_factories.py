from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import bottleneck_resnet_model.resnet_bottleneck_model as bottleneck_sd_model
from bottleneck_resnet_model.model_factory import BOTTLENECK_CONDITIONS, build_bottleneck_model
from cifar_bias_variance_experiment.resnet_cifar_model import ModelConfig as BiasVarianceModelConfig
from cifar_bias_variance_experiment.resnet_cifar_model import ResNetCIFAR as BiasVarianceResNetCIFAR
from cifar_model.model_factory import CIFAR_CONDITIONS, build_cifar_model, shared_parameter_hash
import dropout.bottleneck_dropout.resnet_bottleneck_dropout_model as bottleneck_dropout_model
from experiment_utils.randomness import hash_shared_parameters


def test_cifar_factory_forwards_all_conditions_on_cpu() -> None:
    x = torch.randn(2, 3, 32, 32)
    for condition in CIFAR_CONDITIONS:
        model = build_cifar_model(condition=condition, seed=7, depth=20, pL=0.5, num_classes=100).eval()
        with torch.inference_mode():
            logits = model(x)
        assert tuple(logits.shape) == (2, 100)
        assert torch.isfinite(logits).all()


def test_cifar_conditions_share_initial_trainable_parameters_for_same_seed() -> None:
    hashes = {
        condition: shared_parameter_hash(build_cifar_model(condition=condition, seed=123, depth=20, pL=0.5, num_classes=100))
        for condition in CIFAR_CONDITIONS
    }

    assert len(set(hashes.values())) == 1


def test_bottleneck_factory_forwards_all_conditions_on_cpu() -> None:
    x = torch.randn(1, 3, 64, 64)
    hashes = {}
    for condition in BOTTLENECK_CONDITIONS:
        built = build_bottleneck_model(
            condition=condition,
            seed=11,
            depth=50,
            pL=0.5,
            epochs=1,
            batch_size=1,
            output_dir="",
            num_classes=4,
        )
        built.model.eval()
        hashes[condition] = hash_shared_parameters(built.model)
        with torch.inference_mode():
            logits = built.model(x)
        assert tuple(logits.shape) == (1, 4)
        assert torch.isfinite(logits).all()
    assert len(set(hashes.values())) == 1


def _cifar_survival_probabilities(pL: float, *, depth: int = 20, condition: str = "sd_per_sample") -> list[float]:
    model = build_cifar_model(condition=condition, seed=1, depth=depth, pL=pL, num_classes=100)
    return [block.survival_prob for block in model.layers]


def _bias_variance_survival_probabilities(
    pL: float,
    *,
    depth: int = 20,
    stochastic_depth_mode: str = "per_sample",
) -> list[float]:
    model = BiasVarianceResNetCIFAR(
        BiasVarianceModelConfig(
            seed=1,
            depth=depth,
            sd_on=True,
            final_survival_prob=pL,
            epochs=1,
            batch_size=1,
            output_dir="",
            stochastic_depth_mode=stochastic_depth_mode,
        )
    )
    return [block.survival_prob for block in model.layers]


def _bottleneck_schedule(pL: float, condition: str, attribute: str, *, depth: int = 50) -> list[float]:
    model = build_bottleneck_model(
        condition=condition,
        seed=1,
        depth=depth,
        pL=pL,
        epochs=1,
        batch_size=1,
        output_dir="",
        num_classes=4,
    ).model
    blocks = [
        block
        for stage in (model.stage1, model.stage2, model.stage3, model.stage4)
        for block in stage
    ]
    return [getattr(block, attribute) for block in blocks]


def _cifar_dropout_rates(pL: float, *, depth: int = 20) -> list[float]:
    model = build_cifar_model(condition="dropout", seed=1, depth=depth, pL=pL, num_classes=100)
    return [block.drop_rate for block in model.layers]


def _expected_survival_schedule(total_blocks: int, pL: float) -> list[float]:
    return [1.0 - ((block_index + 1) / total_blocks) * (1.0 - pL) for block_index in range(total_blocks)]


def _expected_dropout_schedule(total_blocks: int, pL: float) -> list[float]:
    return [((block_index + 1) / total_blocks) * (1.0 - pL) for block_index in range(total_blocks)]


def _assert_original_schedule_pair(survival: list[float], dropout: list[float], *, total_blocks: int, pL: float) -> None:
    assert len(survival) == total_blocks
    assert len(dropout) == total_blocks
    assert survival == pytest.approx(_expected_survival_schedule(total_blocks, pL))
    assert dropout == pytest.approx(_expected_dropout_schedule(total_blocks, pL))
    assert survival[0] == pytest.approx(1.0 - (1.0 - pL) / total_blocks)
    assert dropout[0] == pytest.approx((1.0 - pL) / total_blocks)
    assert survival[-1] == pytest.approx(pL)
    assert dropout[-1] == pytest.approx(1.0 - pL)
    assert all(left >= right for left, right in zip(survival, survival[1:]))
    assert all(left <= right for left, right in zip(dropout, dropout[1:]))
    assert all(survival_prob + drop_rate == pytest.approx(1.0) for survival_prob, drop_rate in zip(survival, dropout))


@pytest.mark.parametrize(
    ("total_blocks", "pL"),
    ((54, 0.5), (33, 0.5), (1, 0.7), (7, 0.25), (12, 0.9)),
)
def test_original_one_based_linear_schedule_contract(total_blocks: int, pL: float) -> None:
    survival = _expected_survival_schedule(total_blocks, pL)
    dropout = _expected_dropout_schedule(total_blocks, pL)

    _assert_original_schedule_pair(survival, dropout, total_blocks=total_blocks, pL=pL)


def test_cifar_experiment_schedules_use_54_block_original_schedule() -> None:
    pL = 0.5
    survival_schedules = (
        _cifar_survival_probabilities(pL, depth=110, condition="sd_per_batch"),
        _cifar_survival_probabilities(pL, depth=110, condition="sd_per_sample"),
        _bias_variance_survival_probabilities(pL, depth=110, stochastic_depth_mode="per_batch"),
        _bias_variance_survival_probabilities(pL, depth=110, stochastic_depth_mode="per_sample"),
    )
    dropout = _cifar_dropout_rates(pL, depth=110)

    for survival in survival_schedules:
        _assert_original_schedule_pair(survival, dropout, total_blocks=54, pL=pL)


class _ScheduleOnlyStochasticBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        survival_prob: float,
        downsample: nn.Module | None,
        stochastic_depth_mode: str,
    ) -> None:
        super().__init__()
        self.survival_prob = survival_prob


class _ScheduleOnlyDropoutBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        drop_rate: float,
        downsample: nn.Module | None,
    ) -> None:
        super().__init__()
        self.drop_rate = drop_rate


def test_bottleneck_experiment_schedules_use_33_block_original_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bottleneck_sd_model, "BottleneckBlock", _ScheduleOnlyStochasticBottleneck)
    monkeypatch.setattr(bottleneck_dropout_model, "BottleneckBlockDropout", _ScheduleOnlyDropoutBottleneck)
    pL = 0.5
    per_batch = _bottleneck_schedule(pL, "sd_per_batch", "survival_prob", depth=101)
    per_sample = _bottleneck_schedule(pL, "sd_per_sample", "survival_prob", depth=101)
    dropout = _bottleneck_schedule(pL, "dropout", "drop_rate", depth=101)

    _assert_original_schedule_pair(per_batch, dropout, total_blocks=33, pL=pL)
    _assert_original_schedule_pair(per_sample, dropout, total_blocks=33, pL=pL)


def test_pL_one_disables_stochastic_depth_and_residual_dropout() -> None:
    survival_schedules = (
        _cifar_survival_probabilities(1.0),
        _bias_variance_survival_probabilities(1.0),
        _bottleneck_schedule(1.0, "sd_per_sample", "survival_prob"),
    )
    dropout_schedules = (
        _cifar_dropout_rates(1.0),
        _bottleneck_schedule(1.0, "dropout", "drop_rate"),
    )

    assert all(probability == 1.0 for schedule in survival_schedules for probability in schedule)
    assert all(rate == 0.0 for schedule in dropout_schedules for rate in schedule)
