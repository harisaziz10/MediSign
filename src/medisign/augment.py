"""Augmentation for (30, 227) normalised clips.

With ~14 videos per sign, augmentation is doing a lot of the work. Everything
here is applied *after* normalisation, on the normalised feature layout, and
only at training time.

Included: scale, shift, small rotation, jitter, time stretch, frame dropout,
hand dropout, and mirroring (which swaps the left/right hand blocks and their
flags, because a mirrored right-handed signer is a left-handed signer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    LEFT_HAND_SLICE,
    N_COORDS,
    N_FEATURES,
    N_POINTS,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    SEQ_LEN,
)
from .segment import resample


@dataclass
class AugmentConfig:
    scale: float = 0.12  # +/- fraction
    shift: float = 0.08  # +/- in normalised units
    rotation_deg: float = 10.0
    jitter: float = 0.012
    time_stretch: float = 0.25  # +/- fraction of length
    frame_dropout: float = 0.10  # probability a frame is repeated from its neighbour
    hand_dropout: float = 0.08  # probability one hand is blanked for the whole clip
    mirror: float = 0.5  # probability of mirroring


DEFAULT_AUGMENT = AugmentConfig()


def _as_points(clip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = clip[:, : N_POINTS * N_COORDS].reshape(clip.shape[0], N_POINTS, N_COORDS)
    return coords.copy(), clip[:, -2:].copy()


def _pack(coords: np.ndarray, flags: np.ndarray) -> np.ndarray:
    out = np.empty((coords.shape[0], N_FEATURES), dtype=np.float32)
    out[:, : N_POINTS * N_COORDS] = coords.reshape(coords.shape[0], -1)
    out[:, -2:] = flags
    return out


def mirror_clip(clip: np.ndarray) -> np.ndarray:
    """Flip x and swap the two hand blocks (and their flags)."""
    coords, flags = _as_points(clip)
    coords[:, :, 0] *= -1.0
    left = coords[:, LEFT_HAND_SLICE, :].copy()
    coords[:, LEFT_HAND_SLICE, :] = coords[:, RIGHT_HAND_SLICE, :]
    coords[:, RIGHT_HAND_SLICE, :] = left
    flags = flags[:, ::-1].copy()
    return _pack(coords, flags)


def augment_clip(
    clip: np.ndarray,
    rng: np.random.Generator,
    cfg: AugmentConfig | None = None,
) -> np.ndarray:
    """Return an augmented copy of a (SEQ_LEN, 227) normalised clip."""
    cfg = cfg or DEFAULT_AUGMENT
    clip = np.asarray(clip, dtype=np.float32)

    if rng.random() < cfg.mirror:
        clip = mirror_clip(clip)

    # --- time stretch, then back to SEQ_LEN -------------------------------
    if cfg.time_stretch > 0:
        factor = 1.0 + rng.uniform(-cfg.time_stretch, cfg.time_stretch)
        n = max(4, int(round(clip.shape[0] * factor)))
        clip = resample(resample(clip, n), SEQ_LEN)

    coords, flags = _as_points(clip)

    # --- frame dropout: repeat the previous frame -------------------------
    if cfg.frame_dropout > 0:
        drop = rng.random(coords.shape[0]) < cfg.frame_dropout
        drop[0] = False
        for i in np.flatnonzero(drop):
            coords[i] = coords[i - 1]
            flags[i] = flags[i - 1]

    # --- geometry ---------------------------------------------------------
    scale = 1.0 + rng.uniform(-cfg.scale, cfg.scale)
    coords *= scale

    theta = np.deg2rad(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    cos, sin = np.cos(theta), np.sin(theta)
    x = coords[:, :, 0].copy()
    y = coords[:, :, 1].copy()
    coords[:, :, 0] = cos * x - sin * y
    coords[:, :, 1] = sin * x + cos * y

    shift = rng.uniform(-cfg.shift, cfg.shift, size=(1, 1, N_COORDS)).astype(np.float32)
    # Only the pose block and the hand-wrist slots carry absolute position.
    coords[:, POSE_SLICE, :] += shift
    coords[:, LEFT_HAND_SLICE.start, :] += shift[0]
    coords[:, RIGHT_HAND_SLICE.start, :] += shift[0]

    if cfg.jitter > 0:
        coords += rng.normal(0.0, cfg.jitter, size=coords.shape).astype(np.float32)

    # --- hand dropout -----------------------------------------------------
    if cfg.hand_dropout > 0 and rng.random() < cfg.hand_dropout:
        which = LEFT_HAND_SLICE if rng.random() < 0.5 else RIGHT_HAND_SLICE
        coords[:, which, :] = 0.0
        flags[:, 0 if which is LEFT_HAND_SLICE else 1] = 0.0

    return _pack(coords.astype(np.float32), flags.astype(np.float32))
