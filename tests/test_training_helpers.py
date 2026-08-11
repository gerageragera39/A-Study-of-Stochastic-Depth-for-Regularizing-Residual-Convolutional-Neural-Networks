from __future__ import annotations

import os
import random
import signal
from argparse import Namespace

import numpy as np
import pytest
import torch

from bottleneck_resnet_model.train import topk_metrics
from cifar_model import train as cifar_train
from experiment_utils.randomness import capture_rng_state, restore_rng_state, seed_everything
from experiment_utils.signals import install_signal_handlers
from experiment_utils.metrics import append_metrics_row, last_cumulative_training_time


def test_google4_top5_is_undefined_instead_of_top4() -> None:
    output = torch.tensor([[10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]])
    target = torch.tensor([0, 2])

    top1, top5 = topk_metrics(output, target, num_classes=4)

    assert top1 == 50.0
    assert top5 is None


def test_rng_state_restore_replays_python_numpy_torch_and_dataloader_generator() -> None:
    generator = seed_everything(123)
    state = capture_rng_state(generator)
    expected = (random.random(), np.random.rand(), torch.rand(1), torch.rand(1, generator=generator))

    restore_rng_state(state, generator)
    actual = (random.random(), np.random.rand(), torch.rand(1), torch.rand(1, generator=generator))

    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    assert torch.equal(actual[3], expected[3])


def test_signal_handler_sets_interruption_flag_without_raising() -> None:
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("SIGUSR1 is not available on this platform")
    previous = signal.getsignal(signal.SIGUSR1)
    try:
        state = install_signal_handlers([signal.SIGUSR1])
        os.kill(os.getpid(), signal.SIGUSR1)
        assert state.should_stop is True
        assert state.received_signal == signal.SIGUSR1
        assert state.reason == "SIGUSR1"
    finally:
        signal.signal(signal.SIGUSR1, previous)


def test_cifar_better_checkpoint_tie_breaks_by_lower_loss_but_not_later_equal_epoch() -> None:
    best = {"epoch": 3, "val_top1": 80.0, "val_loss": 1.0}

    assert cifar_train.better_checkpoint({"top1": 81.0, "loss": 9.0}, 4, best)
    assert cifar_train.better_checkpoint({"top1": 80.0, "loss": 0.9}, 4, best)
    assert not cifar_train.better_checkpoint({"top1": 80.0, "loss": 1.0}, 4, best)


def test_cifar_output_dir_is_the_exact_atomic_run_directory(tmp_path) -> None:
    requested = tmp_path / "seed_7"
    args = Namespace(
        output_dir=str(requested),
        active_results_root=None,
        depth=110,
        batch_size=256,
        condition="no_sd",
        seed=7,
    )

    assert cifar_train.output_directory(args) == requested.resolve()
    assert requested.is_dir()


def test_resume_cumulative_time_uses_last_persisted_epoch(tmp_path) -> None:
    path = tmp_path / "metrics.csv"
    append_metrics_row(path, {"record_type": "epoch", "epoch": 1, "cumulative_training_time_seconds": 12.5})
    append_metrics_row(path, {"record_type": "epoch", "epoch": 2, "cumulative_training_time_seconds": 25.75})

    assert last_cumulative_training_time(path) == 25.75
