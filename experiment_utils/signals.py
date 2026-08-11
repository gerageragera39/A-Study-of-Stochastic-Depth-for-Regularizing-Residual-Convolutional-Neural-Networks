"""Signal flag handling for graceful checkpoint-on-timeout behavior."""

from __future__ import annotations

import signal
from dataclasses import dataclass
from types import FrameType
from typing import Iterable


@dataclass
class SignalHandlerState:
    should_stop: bool = False
    received_signal: int | None = None
    reason: str | None = None


def install_signal_handlers(signals_to_handle: Iterable[int] | None = None) -> SignalHandlerState:
    """Install handlers that set a flag instead of raising inside signal context."""
    state = SignalHandlerState()
    if signals_to_handle is None:
        signals_to_handle = (signal.SIGUSR1, signal.SIGTERM)

    def _handler(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001
        state.should_stop = True
        state.received_signal = signum
        try:
            state.reason = signal.Signals(signum).name
        except ValueError:
            state.reason = str(signum)

    for item in signals_to_handle:
        try:
            signal.signal(item, _handler)
        except (OSError, ValueError, AttributeError):
            continue
    return state
