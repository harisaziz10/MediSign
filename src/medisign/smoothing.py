"""Stop the output flickering.

A raw classifier fires 20-30 times a second and will happily flip between two
similar signs. The gate below only emits a word when the model has been
confident about the *same* word for K frames in a row, ignores the idle class,
and then stays quiet for a cooldown so one sign cannot be reported twice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import SMOOTHING as DEFAULT_SMOOTHING
from .config import SmoothingConfig


@dataclass
class Decision:
    sign: str | None
    confidence: float
    state: str  # "idle" | "signing" | "result"
    emitted: bool = False


@dataclass
class PredictionGate:
    cfg: SmoothingConfig = field(default_factory=lambda: DEFAULT_SMOOTHING)
    _streak_label: str | None = None
    _streak: int = 0
    # -inf, not 0.0: the very first result must not be swallowed by the cooldown.
    _last_emit: float = float("-inf")

    def reset(self) -> None:
        self._streak_label = None
        self._streak = 0
        self._last_emit = float("-inf")

    def update(self, label: str, confidence: float, now: float | None = None) -> Decision:
        """Feed one raw prediction; get back what the UI should show."""
        now = time.monotonic() if now is None else now

        if label == self.cfg.idle_label or confidence < self.cfg.confidence_threshold:
            self._streak_label = None
            self._streak = 0
            return Decision(None, confidence, "idle")

        if label == self._streak_label:
            self._streak += 1
        else:
            self._streak_label = label
            self._streak = 1

        if self._streak < self.cfg.consecutive_k:
            return Decision(label, confidence, "signing")

        if now - self._last_emit < self.cfg.cooldown_s:
            return Decision(label, confidence, "signing")

        self._last_emit = now
        self._streak = 0
        self._streak_label = None
        return Decision(label, confidence, "result", emitted=True)
