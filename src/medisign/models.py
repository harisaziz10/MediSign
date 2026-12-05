"""The models. Small on purpose - we have a few hundred clips, not millions.

Level 1 (static, single frame): RandomForest / SVM / MLP via scikit-learn, in
`baselines.py`. They prove the pipeline works end to end.

Level 2 (sequence): the three PyTorch models below on (30, 227).

Why PyTorch + ONNX Runtime: PyTorch is the easiest to read and debug for a
student team, and exporting to ONNX gives us a dependency-light, fast CPU
server that does not need PyTorch installed in production. Both are free and
well documented.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import N_FEATURES, SEQ_LEN


class BiLSTMClassifier(nn.Module):
    """Two-layer bidirectional LSTM + mean/max pooling over time."""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.4) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(N_FEATURES)
        self.lstm = nn.LSTM(
            N_FEATURES,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 30, 227)
        out, _ = self.lstm(self.input_norm(x))
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


class GRUClassifier(nn.Module):
    """Same shape as the BiLSTM but with GRU cells - fewer parameters."""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.4) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(N_FEATURES)
        self.gru = nn.GRU(
            N_FEATURES,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.input_norm(x))
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


class CNN1DClassifier(nn.Module):
    """Temporal 1-D CNN: cheapest to run, often the most robust on small data."""

    def __init__(self, n_classes: int, hidden: int = 128, dropout: float = 0.4) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(N_FEATURES)

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=5, padding=2),
                nn.BatchNorm1d(cout),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        self.body = nn.Sequential(
            block(N_FEATURES, hidden),
            nn.MaxPool1d(2),
            block(hidden, hidden),
            nn.MaxPool1d(2),
            block(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x).transpose(1, 2)  # (B, 227, 30)
        h = self.body(x)
        pooled = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=1)
        return self.head(pooled)


MODELS = {
    "bilstm": BiLSTMClassifier,
    "gru": GRUClassifier,
    "cnn1d": CNN1DClassifier,
}


def build(name: str, n_classes: int, hidden: int = 128, dropout: float = 0.4) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}'. Options: {sorted(MODELS)}")
    return MODELS[name](n_classes=n_classes, hidden=hidden, dropout=dropout)


def example_input(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, SEQ_LEN, N_FEATURES, dtype=torch.float32)
