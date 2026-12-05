"""Reference animations for the Learn / Practice pages.

For each sign we pick the *medoid* clip - the training clip with the smallest
average distance to every other clip of that sign - and ship its normalised
landmarks as compact JSON. The app draws a skeleton from that, so we never
have to redistribute WLASL video, and the learner sees a typical example of the
sign rather than a random (possibly odd) one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import N_POINTS, REFERENCE_JSON, SEQ_LEN


def medoid_index(clips: np.ndarray) -> int:
    """Index of the clip closest to all the others (L2 over the flattened clip)."""
    flat = clips.reshape(len(clips), -1)
    if len(flat) == 1:
        return 0
    d = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1)
    return int(np.argmin(d.sum(axis=1)))


def clip_to_json(clip: np.ndarray, decimals: int = 3) -> dict:
    """Compact JSON payload: rounded points + per-frame hand flags."""
    coords = clip[:, : N_POINTS * 3].reshape(clip.shape[0], N_POINTS, 3)
    return {
        "frames": np.round(coords, decimals).tolist(),
        "hands": clip[:, -2:].astype(int).tolist(),
        "n_frames": int(clip.shape[0]),
        "n_points": N_POINTS,
    }


def build_references(
    X: np.ndarray, y: np.ndarray, labels: list[str], out: Path = REFERENCE_JSON
) -> dict:
    """Write one medoid animation per label. Returns the payload."""
    payload: dict[str, dict] = {}
    for i, name in enumerate(labels):
        members = X[y == i]
        if len(members) == 0:
            continue
        clip = members[medoid_index(members)]
        payload[name] = clip_to_json(clip)
        payload[name]["n_examples"] = int(len(members))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_references(path: Path = REFERENCE_JSON) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def synthetic_reference(seed: int = 0) -> dict:
    """A gentle placeholder wave, so the UI has something to draw before training.

    Clearly fake and labelled as such in the API response - never used for
    evaluation, only so the Learn page is not empty on a fresh clone.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, SEQ_LEN)
    pts = np.zeros((SEQ_LEN, N_POINTS, 3), dtype=np.float32)
    # a crude upper body
    pts[:, 11] = (-0.5, 0.0, 0.0)
    pts[:, 12] = (0.5, 0.0, 0.0)
    pts[:, 0] = (0.0, -0.75, 0.0)
    pts[:, 13] = (-0.75, 0.55, 0.0)
    pts[:, 14] = (0.75, 0.55, 0.0)
    for f in range(SEQ_LEN):
        swing = 0.25 * np.sin(t[f] + rng.normal(0, 0.01))
        pts[f, 15] = (-0.8 + swing, 0.9, 0.0)
        pts[f, 16] = (0.8 + swing, -0.3 + 0.1 * np.cos(t[f]), 0.0)
        base = pts[f, 16]
        for j in range(21):
            angle = 2 * np.pi * j / 21
            pts[f, 33 + 21 + j] = base + np.array(
                [0.09 * np.cos(angle), 0.09 * np.sin(angle) - 0.07, 0.0], dtype=np.float32
            )
    return {
        "frames": np.round(pts, 3).tolist(),
        "hands": [[0, 1]] * SEQ_LEN,
        "n_frames": SEQ_LEN,
        "n_points": N_POINTS,
        "placeholder": True,
    }
