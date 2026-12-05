"""Turn MediaPipe output into our fixed 227-value feature vector.

One implementation, used by extraction, training and the live backend, so the
browser and the training pipeline can never drift apart.

Layout of one frame (227 floats):
    [0  : 99 )  33 pose points   x,y,z
    [99 : 162)  21 left-hand points   x,y,z
    [162: 225)  21 right-hand points  x,y,z
    [225]       1.0 if a left hand was detected else 0.0
    [226]       1.0 if a right hand was detected else 0.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    LEFT_HAND_SLICE,
    N_COORDS,
    N_FEATURES,
    N_HAND,
    N_POINTS,
    N_POSE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
)


@dataclass
class FrameLandmarks:
    """Raw landmarks for a single frame, straight out of MediaPipe.

    Any of the three may be ``None`` when nothing was detected.
    """

    pose: np.ndarray | None = None        # (33, 3)
    left_hand: np.ndarray | None = None   # (21, 3)
    right_hand: np.ndarray | None = None  # (21, 3)

    def __post_init__(self) -> None:
        self.pose = _check(self.pose, N_POSE, "pose")
        self.left_hand = _check(self.left_hand, N_HAND, "left_hand")
        self.right_hand = _check(self.right_hand, N_HAND, "right_hand")


def _check(arr: np.ndarray | None, n: int, name: str) -> np.ndarray | None:
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape != (n, N_COORDS):
        raise ValueError(f"{name} must have shape ({n}, {N_COORDS}), got {arr.shape}")
    return arr


def points_to_vector(frame: FrameLandmarks) -> np.ndarray:
    """Flatten one frame into the raw (un-normalised) 227-vector."""
    points = np.zeros((N_POINTS, N_COORDS), dtype=np.float32)
    if frame.pose is not None:
        points[POSE_SLICE] = frame.pose
    if frame.left_hand is not None:
        points[LEFT_HAND_SLICE] = frame.left_hand
    if frame.right_hand is not None:
        points[RIGHT_HAND_SLICE] = frame.right_hand

    vector = np.zeros(N_FEATURES, dtype=np.float32)
    vector[: N_POINTS * N_COORDS] = points.reshape(-1)
    vector[-2] = float(frame.left_hand is not None)
    vector[-1] = float(frame.right_hand is not None)
    return vector


def vector_to_points(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`points_to_vector` (ignores the flags)."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.shape[0] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} features, got {vector.shape[0]}")
    pts = vector[: N_POINTS * N_COORDS].reshape(N_POINTS, N_COORDS)
    return pts[POSE_SLICE], pts[LEFT_HAND_SLICE], pts[RIGHT_HAND_SLICE]


def hand_flags(clip: np.ndarray) -> np.ndarray:
    """(T, 2) array of left/right hand-present flags for a clip."""
    return np.asarray(clip, dtype=np.float32)[:, -2:]


def frames_to_clip(frames: list[FrameLandmarks]) -> np.ndarray:
    """(T, 227) raw clip from a list of frames."""
    if not frames:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    return np.stack([points_to_vector(f) for f in frames]).astype(np.float32)


def mediapipe_pose_to_array(landmark_list, n: int = N_POSE) -> np.ndarray | None:
    """Convert a MediaPipe landmark list (python solution or tasks API) to (n, 3)."""
    if landmark_list is None:
        return None
    points = getattr(landmark_list, "landmark", landmark_list)
    if points is None or len(points) == 0:
        return None
    out = np.zeros((n, N_COORDS), dtype=np.float32)
    for i, lm in enumerate(points[:n]):
        out[i] = (lm.x, lm.y, getattr(lm, "z", 0.0))
    return out
