"""Loading clips and building honest splits.

`metadata.csv` is the index of everything we have: one row per clip, with the
label, the signer, and where the clip came from (wlasl / own). Splits are
grouped by signer, never random - see :func:`grouped_folds`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import LANDMARK_DIR, METADATA_CSV, N_FEATURES, SEQ_LEN, all_labels

METADATA_FIELDS = [
    "clip_id",
    "label",
    "signer_id",
    "source",  # "wlasl" | "own"
    "split_hint",  # WLASL's own split, kept for reference only
    "path",
    "n_frames_original",
    "video_id",
]


@dataclass
class Clip:
    clip_id: str
    label: str
    signer_id: str
    source: str
    path: Path

    def load(self) -> np.ndarray:
        arr = np.load(self.path).astype(np.float32)
        if arr.shape != (SEQ_LEN, N_FEATURES):
            raise ValueError(f"{self.path} has shape {arr.shape}, expected {(SEQ_LEN, N_FEATURES)}")
        return arr


def write_metadata(rows: list[dict], path: Path = METADATA_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in METADATA_FIELDS})


def read_metadata(path: Path = METADATA_CSV) -> list[Clip]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/extract_wlasl_landmarks.py first."
        )
    clips: list[Clip] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = Path(row["path"])
            if not p.is_absolute():
                p = LANDMARK_DIR / p
            clips.append(
                Clip(
                    clip_id=row["clip_id"],
                    label=row["label"],
                    signer_id=row["signer_id"],
                    source=row["source"],
                    path=p,
                )
            )
    return clips


def load_dataset(
    clips: list[Clip] | None = None,
    labels: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return ``(X, y, groups, labels)``.

    X: (N, 30, 227) float32, y: (N,) int, groups: (N,) signer ids as strings.
    """
    clips = clips if clips is not None else read_metadata()
    labels = labels or all_labels()
    index = {name: i for i, name in enumerate(labels)}

    xs, ys, gs = [], [], []
    for clip in clips:
        if clip.label not in index:
            continue
        xs.append(clip.load())
        ys.append(index[clip.label])
        gs.append(clip.signer_id)
    if not xs:
        raise RuntimeError("no clips loaded - is metadata.csv empty?")
    return (
        np.stack(xs).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(gs, dtype=object),
        labels,
    )


def grouped_folds(groups: np.ndarray, n_folds: int, seed: int = 42) -> list[np.ndarray]:
    """Split *signers* (not clips) into n folds. A signer is never in two folds.

    This is the only split we report headline numbers from. A random split over
    clips leaks: the same person's other takes of the same word end up in train
    and test, and the score looks far better than it is.
    """
    rng = np.random.default_rng(seed)
    unique = np.array(sorted({str(g) for g in groups}))
    rng.shuffle(unique)
    buckets = np.array_split(unique, n_folds)
    return [np.array([i for i, g in enumerate(groups) if str(g) in set(b)]) for b in buckets]


def random_split(n: int, test_frac: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """A deliberately leaky random split - reported only to show the gap."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_frac))
    return idx[:cut], idx[cut:]


def class_counts(y: np.ndarray, labels: list[str]) -> dict[str, int]:
    return {labels[i]: int((y == i).sum()) for i in range(len(labels))}
