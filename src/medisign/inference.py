"""Serving-side recogniser: normalise -> resample -> model -> smoothing.

Uses ONNX Runtime when `medisign.onnx` exists (fast, no PyTorch needed), and
falls back to a PyTorch checkpoint. Exactly the same preprocessing functions as
training, imported, not re-implemented - that is the whole point.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import LABEL_MAP_JSON, MODEL_DIR, N_FEATURES, ONNX_MODEL, SEQ_LEN
from .normalise import normalise_clip
from .segment import resample


class Recogniser:
    """Loads whatever model is available and classifies (T, 227) raw clips."""

    def __init__(
        self,
        onnx_path: Path = ONNX_MODEL,
        label_map_path: Path = LABEL_MAP_JSON,
        torch_ckpt: Path | None = None,
    ) -> None:
        self.labels: list[str] = []
        self.backend = "none"
        self._session = None
        self._torch_model = None

        if Path(label_map_path).exists():
            self.labels = json.loads(Path(label_map_path).read_text(encoding="utf-8"))["labels"]

        if Path(onnx_path).exists():
            try:
                import onnxruntime as ort

                self._session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"]
                )
                self._input_name = self._session.get_inputs()[0].name
                self.backend = "onnx"
                return
            except Exception as exc:  # pragma: no cover - depends on local install
                print(f"[recogniser] ONNX load failed ({exc}); trying PyTorch")

        ckpt = torch_ckpt or _latest_ckpt()
        if ckpt and ckpt.exists():
            try:
                import torch

                from .models import build

                blob = torch.load(ckpt, map_location="cpu", weights_only=False)
                self.labels = blob.get("labels", self.labels)
                model = build(
                    blob.get("model_name", "cnn1d"),
                    n_classes=len(self.labels),
                    hidden=blob.get("hidden", 128),
                    dropout=blob.get("dropout", 0.4),
                )
                model.load_state_dict(blob["state_dict"])
                model.eval()
                self._torch_model = model
                self.backend = "torch"
            except Exception as exc:  # pragma: no cover
                print(f"[recogniser] PyTorch load failed ({exc})")

    @property
    def ready(self) -> bool:
        return self.backend != "none" and bool(self.labels)

    def preprocess(self, frames: np.ndarray, normalised: bool = False) -> np.ndarray:
        """(T, 227) -> (1, 30, 227) normalised, resampled.

        ``frames`` are raw browser landmarks by default. Pass ``normalised=True`` if
        they have already been through ``normalise_frame`` (the live segmenter works
        on normalised frames). Normalising twice is NOT harmless: the second pass
        re-centres each hand on its body-relative wrist slot and destroys the hand
        shape, so the model would be fed garbage.
        """
        frames = np.asarray(frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != N_FEATURES:
            raise ValueError(f"expected (T, {N_FEATURES}), got {frames.shape}")
        clip = resample(frames if normalised else normalise_clip(frames), SEQ_LEN)
        return clip[None, ...].astype(np.float32)

    def predict(
        self, frames: np.ndarray, normalised: bool = False
    ) -> tuple[str, float, np.ndarray]:
        """Returns ``(label, confidence, full_probability_vector)``."""
        if not self.ready:
            raise RuntimeError("no model loaded - train and export one first")
        batch = self.preprocess(frames, normalised=normalised)

        if self.backend == "onnx":
            logits = self._session.run(None, {self._input_name: batch})[0]
            probs = _softmax(np.asarray(logits, dtype=np.float32))[0]
        else:
            import torch

            with torch.no_grad():
                logits = self._torch_model(torch.from_numpy(batch))
                probs = torch.softmax(logits, dim=1).numpy()[0]

        idx = int(np.argmax(probs))
        return self.labels[idx], float(probs[idx]), probs


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _latest_ckpt() -> Path | None:
    candidates = sorted(MODEL_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None