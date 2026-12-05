"""Turn a variable-length stream of frames into one fixed (30, 227) clip.

Two jobs:
  1. ``resample`` - any clip, any length, out as exactly SEQ_LEN frames. Used
     identically for WLASL training clips (trimmed by frame_start/frame_end)
     and for live windows, so the model sees the same thing in both worlds.
  2. ``LiveSegmenter`` - watches motion energy on the live stream and decides
     when a sign starts and stops, with a fixed-window fallback.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .config import SEGMENT as DEFAULT_SEGMENT
from .config import N_FEATURES, SEQ_LEN, SegmentConfig

# Hand coordinates occupy [99, 225) of the feature vector.
HANDS = slice(99, 225)


def resample(clip: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
    """Linearly resample a (T, F) clip to exactly ``length`` frames.

    Coordinates are interpolated; the two hand-present flags are nearest-
    neighbour sampled so they stay 0/1 instead of becoming 0.5.
    """
    clip = np.asarray(clip, dtype=np.float32)
    if clip.ndim != 2:
        raise ValueError(f"expected a 2-D clip, got {clip.shape}")
    t, f = clip.shape
    if t == 0:
        return np.zeros((length, f or N_FEATURES), dtype=np.float32)
    if t == 1:
        return np.repeat(clip, length, axis=0).astype(np.float32)

    src = np.linspace(0.0, t - 1.0, num=t, dtype=np.float64)
    dst = np.linspace(0.0, t - 1.0, num=length, dtype=np.float64)
    out = np.empty((length, f), dtype=np.float32)
    for c in range(f):
        out[:, c] = np.interp(dst, src, clip[:, c])
    nearest = np.rint(dst).astype(int)
    out[:, -2:] = clip[nearest][:, -2:]
    return out


def motion_energy(clip: np.ndarray) -> np.ndarray:
    """Per-frame motion: mean absolute change of the hand points vs previous frame."""
    clip = np.asarray(clip, dtype=np.float32)
    if clip.shape[0] < 2:
        return np.zeros(clip.shape[0], dtype=np.float32)
    diff = np.abs(np.diff(clip[:, HANDS], axis=0)).mean(axis=1)
    return np.concatenate([[0.0], diff]).astype(np.float32)


class State(str, Enum):
    IDLE = "idle"
    SIGNING = "signing"


@dataclass
class Segment:
    frames: np.ndarray  # (T, 227) frames of the detected sign
    reason: str  # "motion-stop" | "max-length"


class LiveSegmenter:
    """Streaming sign-boundary detector.

    Feed it one normalised frame at a time. It returns a :class:`Segment` on
    the frame where a sign ends, otherwise ``None``. When no clear boundary is
    found, :meth:`fixed_window` gives a rolling ~2 s window instead, so the
    system still answers on continuous signing.
    """

    def __init__(self, cfg: SegmentConfig | None = None) -> None:
        self.cfg = cfg or DEFAULT_SEGMENT
        self.reset()

    def reset(self) -> None:
        self.state = State.IDLE
        self._buffer: list[np.ndarray] = []
        self._prev: np.ndarray | None = None
        self._still = 0
        self._window: deque[np.ndarray] = deque(maxlen=self.cfg.window_frames)

    def _energy(self, frame: np.ndarray) -> float:
        if self._prev is None:
            return 0.0
        return float(np.abs(frame[HANDS] - self._prev[HANDS]).mean())

    def _emit(self, reason: str) -> Segment | None:
        frames = np.stack(self._buffer) if self._buffer else None
        self._buffer = []
        self._still = 0
        self.state = State.IDLE
        if frames is None or frames.shape[0] < self.cfg.min_frames:
            return None
        return Segment(frames=frames, reason=reason)

    def push(self, frame: np.ndarray) -> Segment | None:
        """Feed one normalised frame. Returns a Segment when a sign just ended."""
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        energy = self._energy(frame)
        self._prev = frame
        self._window.append(frame)

        has_hand = bool(frame[-2] > 0.5 or frame[-1] > 0.5)

        if self.state is State.IDLE:
            if has_hand and energy > self.cfg.motion_start:
                self.state = State.SIGNING
                self._buffer = [frame]
                self._still = 0
            return None

        self._buffer.append(frame)
        if energy < self.cfg.motion_stop or not has_hand:
            self._still += 1
        else:
            self._still = 0

        if self._still >= self.cfg.stop_frames:
            return self._emit("motion-stop")
        if len(self._buffer) >= self.cfg.max_frames:
            return self._emit("max-length")
        return None

    def fixed_window(self) -> np.ndarray | None:
        """The rolling ~2 s window, for the fallback path."""
        if len(self._window) < self.cfg.min_frames:
            return None
        return np.stack(self._window)
