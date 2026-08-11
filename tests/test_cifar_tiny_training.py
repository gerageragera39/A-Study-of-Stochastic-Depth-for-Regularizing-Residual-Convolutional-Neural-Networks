from __future__ import annotations

import argparse
import csv
import json

from cifar_model.train import run_training


def test_cifar_synthetic_one_epoch_training_writes_test_row_done_and_checkpoints(tmp_path) -> None:
    args = argparse.Namespace(
        dataset="cifar100",
        condition="no_sd",
        epochs=1,
        lr=0.1,
        lr_milestones=None,
        lr_gamma=0.1,
        batch_size=4,
        seed=123,
        pL=0.5,
        num_workers=0,
        precision="fp32",
        output_dir=str(tmp_path),
        active_results_root=None,
        archive_results_root=None,
        resume=False,
        checkpoint_every=1,
        performance_mode=False,
        deterministic=False,
        compile=False,
        data_dir="unused",
        split_dir="unused",
        depth=20,
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=True,
        benchmark_epochs=None,
        full_load_verify_every=1,
        smoke_train_size=8,
        smoke_val_size=4,
        smoke_test_size=4,
    )

    run_dir = run_training(args, synthetic=True)

    assert (run_dir / "DONE").exists()
    assert (run_dir / "best_model.pth").exists()
    assert (run_dir / "last_model.pth").exists()
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "test_complete"
    rows = list(csv.DictReader((run_dir / "metrics.csv").open(newline="", encoding="utf-8")))
    assert [row["record_type"] for row in rows] == ["epoch", "test"]
    assert rows[-1]["test_top1"] != ""
