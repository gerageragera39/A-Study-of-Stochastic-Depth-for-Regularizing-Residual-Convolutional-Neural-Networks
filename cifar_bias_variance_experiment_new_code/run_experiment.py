"""Modern module entry point for CIFAR-100 bias-variance experiments."""

from __future__ import annotations

try:
    from .run_bias_variance_experiment import main
except ImportError:  # pragma: no cover - direct script fallback
    from run_bias_variance_experiment import main


if __name__ == "__main__":
    main()
