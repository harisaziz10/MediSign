"""Make features independent of where the signer stands and how big they are.

Rules (from the design file):
  * Pose: subtract the shoulder midpoint, divide by shoulder width.
  * Hands: subtract the wrist, divide by hand size (mean distance wrist->points),
    then store the wrist position expressed in the *pose* frame, so we keep
    "where the hand is relative to the body" without keeping "where the body is".
  * A missing hand stays all-zeros and its flag stays 0.

The result has the same 227 layout, so everything downstream is unchanged.
"""

from __future__ import annotations

import numpy as np

from .config import (
    EPS,
    LEFT_HAND_SLICE,
    LEFT_SHOULDER,
    N_COORDS,
    N_FEATURES,
    N_POINTS,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
)


def _normalise_hand(hand: np.ndarray, wrist_in_pose_frame: np.ndarray) -> np.ndarray:
    """Hand points relative to their own wrist and scale; wrist keeps body context."""
    wrist = hand[0].copy()
    centred = hand - wrist
    size = float(np.linalg.norm(centred, axis=1).mean())
    if size < EPS:
        return np.zeros_like(hand)
    scaled = centred / size
    # Point 0 (the wrist) is all-zeros after centring, so reuse that slot to
    # carry the body-relative wrist position.
    scaled[0] = wrist_in_pose_frame
    return scaled


def normalise_frame(vector: np.ndarray) -> np.ndarray:
    """Normalise one raw 227-vector. Returns a new array."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.shape[0] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} features, got {vector.shape[0]}")

    points = vector[: N_POINTS * N_COORDS].reshape(N_POINTS, N_COORDS).copy()
    flags = vector[-2:].copy()

    pose = points[POSE_SLICE]
    left = points[LEFT_HAND_SLICE]
    right = points[RIGHT_HAND_SLICE]

    pose_present = bool(np.any(np.abs(pose) > EPS))
    if pose_present:
        origin = (pose[LEFT_SHOULDER] + pose[RIGHT_SHOULDER]) / 2.0
        width = float(np.linalg.norm(pose[LEFT_SHOULDER] - pose[RIGHT_SHOULDER]))
        scale = width if width > EPS else 1.0
    else:
        origin = np.zeros(N_COORDS, dtype=np.float32)
        scale = 1.0

    out = np.zeros((N_POINTS, N_COORDS), dtype=np.float32)
    if pose_present:
        out[POSE_SLICE] = (pose - origin) / scale

    for sl, hand, present in (
        (LEFT_HAND_SLICE, left, flags[0] > 0.5),
        (RIGHT_HAND_SLICE, right, flags[1] > 0.5),
    ):
        if not present or not np.any(np.abs(hand) > EPS):
            continue
        wrist_body = ((hand[0] - origin) / scale).astype(np.float32)
        out[sl] = _normalise_hand(hand, wrist_body)

    result = np.zeros(N_FEATURES, dtype=np.float32)
    result[: N_POINTS * N_COORDS] = out.reshape(-1)
    result[-2:] = flags
    return result


def normalise_clip(clip: np.ndarray) -> np.ndarray:
    """Normalise a (T, 227) clip frame by frame."""
    clip = np.asarray(clip, dtype=np.float32)
    if clip.ndim != 2 or clip.shape[1] != N_FEATURES:
        raise ValueError(f"expected (T, {N_FEATURES}) clip, got {clip.shape}")
    if clip.shape[0] == 0:
        return clip.copy()
    return np.stack([normalise_frame(f) for f in clip]).astype(np.float32)
