"""Shared pytest configuration for CPU-only thesis pipeline smoke tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(autouse=True)
def _cpu_test_defaults(monkeypatch: pytest.MonkeyPatch):
    """Keep tests independent from cluster environment defaults."""
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("ACTIVE_RESULTS_ROOT", raising=False)
    monkeypatch.delenv("HPCVAULT", raising=False)
