"""CIFAR-100 ResNet training package."""

from .model_factory import CIFAR_CONDITIONS, build_cifar_model

__all__ = ["CIFAR_CONDITIONS", "build_cifar_model"]
