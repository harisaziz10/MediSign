"""Level 1: static single-frame baselines.

These answer one question - "are the features any good at all?" - before we
spend time on sequence models. Each clip becomes a single feature vector
(mean + std + first + last frame), and we fit a RandomForest, an SVM and a
small MLP on it.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def flatten_static(X: np.ndarray) -> np.ndarray:
    """(N, 30, 227) -> (N, 227*4) summary vector."""
    X = np.asarray(X, dtype=np.float32)
    return np.concatenate(
        [X.mean(axis=1), X.std(axis=1), X[:, 0, :], X[:, -1, :]], axis=1
    ).astype(np.float32)


def build_baselines(seed: int = 42) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1
        ),
        "svm_rbf": make_pipeline(
            StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, random_state=seed)
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                alpha=1e-3,
                max_iter=800,
                random_state=seed,
            ),
        ),
    }
