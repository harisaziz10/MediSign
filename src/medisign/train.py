"""Training loop shared by the CLI scripts and the CV runner.

Deliberately plain: one function that trains one model on one split and gives
back the best weights plus a history. No trainer framework to explain in a viva.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .augment import DEFAULT_AUGMENT, AugmentConfig, augment_clip
from .config import LABEL_MAP_JSON, TrainConfig
from .models import build


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)  # cuDNN RNN kernels are not deterministic


class ClipDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        seed: int = 42,
        cfg: AugmentConfig | None = None,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.augment = augment
        self.cfg = cfg or DEFAULT_AUGMENT
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        clip = self.X[i]
        if self.augment:
            clip = augment_clip(clip, self.rng, self.cfg)
        return torch.from_numpy(np.ascontiguousarray(clip)), int(self.y[i])


@dataclass
class History:
    train_loss: list[float]
    val_loss: list[float]
    val_acc: list[float]
    best_epoch: int
    best_val_acc: float


def train_one(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    cfg: TrainConfig,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[nn.Module, History]:
    set_seed(cfg.seed)
    model = build(model_name, n_classes, hidden=cfg.hidden, dropout=cfg.dropout).to(device)

    train_loader = DataLoader(
        ClipDataset(X_train, y_train, augment=cfg.augment, seed=cfg.seed),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(y_train) > cfg.batch_size,
    )
    val_loader = DataLoader(ClipDataset(X_val, y_val), batch_size=cfg.batch_size)

    # Class weights: idle usually dwarfs the sign classes.
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(
        np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / n_classes, 0.0),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg.epochs)

    hist = History([], [], [], 0, 0.0)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stale = 0

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach()) * len(yb)
        scheduler.step()
        hist.train_loss.append(total / max(len(y_train), 1))

        model.eval()
        correct, vloss = 0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vloss += float(criterion(logits, yb).detach()) * len(yb)
                correct += int((logits.argmax(1) == yb).sum())
        acc = correct / max(len(y_val), 1)
        hist.val_loss.append(vloss / max(len(y_val), 1))
        hist.val_acc.append(acc)

        if acc > hist.best_val_acc:
            hist.best_val_acc, hist.best_epoch = acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(
                f"  epoch {epoch:3d}  train {hist.train_loss[-1]:.3f}  "
                f"val {hist.val_loss[-1]:.3f}  acc {acc:.3f}"
            )
        if stale >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (best {hist.best_val_acc:.3f})")
            break

    model.load_state_dict(best_state)
    return model, hist


def predict_proba(model: nn.Module, X: np.ndarray, device: str = "cpu", batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch])).float().to(device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def save_label_map(labels: list[str], path: Path = LABEL_MAP_JSON, extra: dict | None = None) -> None:
    """The label map travels with the model. Never infer class order elsewhere."""
    payload = {"labels": labels, "index": {name: i for i, name in enumerate(labels)}}
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_label_map(path: Path = LABEL_MAP_JSON) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["labels"]


def config_to_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)
