"""MediSign FastAPI service.

The browser does the camera work and MediaPipe; it sends us *landmarks only*,
never pixels. We do normalisation, segmentation, the model and the smoothing -
the same code paths used in training, imported from the same package.

    uvicorn backend.app:app --reload --port 8000
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medisign.config import (  # noqa: E402
    CATEGORIES,
    CORS_ORIGINS,
    DESCRIPTIONS,
    IDLE_LABEL,
    LANDMARK_DIR,
    N_FEATURES,
    OWN_DIR,
    SEGMENT,
    SEQ_LEN,
    SIGNS,
    SMOOTHING,
    SmoothingConfig,
)
from medisign.dataset import read_metadata  # noqa: E402
from medisign.inference import Recogniser  # noqa: E402
from medisign.normalise import normalise_frame  # noqa: E402
from medisign.reference import load_references, synthetic_reference  # noqa: E402
from medisign.segment import LiveSegmenter  # noqa: E402
from medisign.smoothing import PredictionGate  # noqa: E402

app = FastAPI(title="MediSign", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

RECOGNISER = Recogniser()
REFERENCES = load_references()
FEEDBACK_DIR = OWN_DIR / "feedback"
COLLECT_DIR = OWN_DIR / "collected"
for _d in (FEEDBACK_DIR, COLLECT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _example_counts() -> dict[str, int]:
    try:
        counts: dict[str, int] = {}
        for clip in read_metadata():
            counts[clip.label] = counts.get(clip.label, 0) + 1
        return counts
    except Exception:
        return {}


EXAMPLE_COUNTS = _example_counts()


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

class SignInfo(BaseModel):
    name: str
    category: str
    description: str
    examples: int = 0
    has_reference: bool = False


class Health(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    n_classes: int
    seq_len: int
    n_features: int
    version: str


class ClipPayload(BaseModel):
    """A clip of raw (un-normalised) landmark frames from the browser."""

    frames: list[list[float]] = Field(..., description="(T, 227) raw landmark frames")
    label: str | None = None
    signer_id: str | None = None
    consent: bool = False
    note: str | None = None


# --------------------------------------------------------------------------
# REST
# --------------------------------------------------------------------------

@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(
        status="ok",
        model_loaded=RECOGNISER.ready,
        backend=RECOGNISER.backend,
        n_classes=len(RECOGNISER.labels),
        seq_len=SEQ_LEN,
        n_features=N_FEATURES,
        version=app.version,
    )


@app.get("/signs", response_model=list[SignInfo])
def signs() -> list[SignInfo]:
    category_of = {s: c for c, items in CATEGORIES.items() for s in items}
    out = []
    for name in SIGNS:
        out.append(
            SignInfo(
                name=name,
                category=category_of.get(name, "Other"),
                description=DESCRIPTIONS.get(name, ""),
                examples=EXAMPLE_COUNTS.get(name, 0),
                has_reference=name in REFERENCES,
            )
        )
    return out


@app.get("/config")
def live_config() -> dict:
    return {
        "smoothing": {
            "confidence_threshold": SMOOTHING.confidence_threshold,
            "consecutive_k": SMOOTHING.consecutive_k,
            "cooldown_s": SMOOTHING.cooldown_s,
        },
        "segment": {
            "motion_start": SEGMENT.motion_start,
            "motion_stop": SEGMENT.motion_stop,
            "min_frames": SEGMENT.min_frames,
            "max_frames": SEGMENT.max_frames,
            "window_frames": SEGMENT.window_frames,
        },
        "seq_len": SEQ_LEN,
        "n_features": N_FEATURES,
        "idle_label": IDLE_LABEL,
    }


@app.get("/reference/{sign}")
def reference(sign: str) -> dict:
    """A representative landmark animation, so the app can draw a skeleton.

    We never serve the original WLASL video - only the medoid clip's points.
    """
    key = sign.replace("_", " ").lower()
    if key in REFERENCES:
        return {"sign": key, **REFERENCES[key]}
    if key in DESCRIPTIONS:
        # Nothing trained yet: hand back a clearly-marked placeholder so the UI
        # still has something to draw on a fresh clone.
        return {"sign": key, **synthetic_reference(abs(hash(key)) % 1000)}
    raise HTTPException(status_code=404, detail=f"unknown sign '{sign}'")


@app.post("/feedback")
def feedback(payload: ClipPayload) -> dict:
    """Save a user-corrected clip, only when they opted in."""
    if not payload.consent:
        raise HTTPException(status_code=403, detail="consent required to store a clip")
    if not payload.label:
        raise HTTPException(status_code=400, detail="label required")
    clip = _as_clip(payload.frames)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"fb_{payload.label.replace(' ', '_')}_{stamp}"
    np.save(FEEDBACK_DIR / f"{name}.npy", clip)
    (FEEDBACK_DIR / f"{name}.json").write_text(
        json.dumps(
            {
                "clip_id": name,
                "label": payload.label,
                "signer_id": payload.signer_id or "anon",
                "source": "feedback",
                "note": payload.note,
                "saved_at": stamp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"saved": name, "frames": int(clip.shape[0])}


@app.post("/collect")
def collect(payload: ClipPayload) -> dict:
    """Save an own-recording clip (idle class / unseen-signer test set)."""
    if not payload.consent:
        raise HTTPException(status_code=403, detail="consent required to store a clip")
    if not payload.signer_id:
        raise HTTPException(status_code=400, detail="signer_id required")
    label = payload.label or IDLE_LABEL
    clip = _as_clip(payload.frames)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = f"own_{payload.signer_id}_{label.replace(' ', '_')}_{stamp}"
    np.save(COLLECT_DIR / f"{name}.npy", clip)
    (COLLECT_DIR / f"{name}.json").write_text(
        json.dumps(
            {
                "clip_id": name,
                "label": label,
                "signer_id": payload.signer_id,
                "source": "own",
                "split_hint": "own-test",
                "path": str(COLLECT_DIR / f"{name}.npy"),
                "n_frames_original": int(clip.shape[0]),
                "video_id": "",
                "recorded_at": stamp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"saved": name, "frames": int(clip.shape[0])}


@app.get("/collect")
def list_collected(signer_id: str | None = None) -> list[dict]:
    rows = []
    for meta in sorted(COLLECT_DIR.glob("*.json")):
        row = json.loads(meta.read_text(encoding="utf-8"))
        if signer_id and row.get("signer_id") != signer_id:
            continue
        rows.append(row)
    return rows


@app.delete("/collect/{clip_id}")
def delete_collected(clip_id: str) -> dict:
    meta = COLLECT_DIR / f"{clip_id}.json"
    npy = COLLECT_DIR / f"{clip_id}.npy"
    if not meta.exists():
        raise HTTPException(status_code=404, detail="not found")
    meta.unlink(missing_ok=True)
    npy.unlink(missing_ok=True)
    return {"deleted": clip_id}


@app.post("/recognize")
def recognize_once(payload: ClipPayload) -> dict:
    """One-shot classification of a complete clip (used by Practice and tests)."""
    if not RECOGNISER.ready:
        raise HTTPException(status_code=503, detail="no model loaded")
    clip = _as_clip(payload.frames)
    label, conf, probs = RECOGNISER.predict(clip)
    return {
        "sign": label,
        "confidence": conf,
        "top": _top_k(probs, 3),
        "state": "result",
    }


def _as_clip(frames: list[list[float]]) -> np.ndarray:
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != N_FEATURES:
        raise HTTPException(
            status_code=400, detail=f"frames must be (T, {N_FEATURES}), got {list(arr.shape)}"
        )
    if arr.shape[0] < 2:
        raise HTTPException(status_code=400, detail="need at least 2 frames")
    return arr


def _top_k(probs: np.ndarray, k: int) -> list[dict]:
    order = np.argsort(probs)[::-1][:k]
    return [{"sign": RECOGNISER.labels[i], "confidence": float(probs[i])} for i in order]


# --------------------------------------------------------------------------
# WebSocket
# --------------------------------------------------------------------------

@app.websocket("/ws/recognize")
async def ws_recognize(ws: WebSocket) -> None:
    """Streaming recognition.

    Client sends: {"type": "frame", "frame": [227 floats]}
                  {"type": "reset"}
                  {"type": "config", "threshold": 0.8, "k": 4}
    Server sends: {"sign": str|null, "confidence": float,
                   "state": "idle"|"signing"|"result", "top": [...]}
    """
    await ws.accept()
    segmenter = LiveSegmenter(SEGMENT)
    # The live path classifies once per *finished sign*, not once per frame, so the
    # gate sees one prediction per sign. The default consecutive_k (4) is meant for
    # per-frame predictions and would mean signing the same word four times in a row
    # before anything appeared. The segmenter already provides the stability.
    live_cfg = SmoothingConfig(**vars(SMOOTHING))
    live_cfg.consecutive_k = 1
    gate = PredictionGate(live_cfg)

    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type", "frame")

            if kind == "reset":
                segmenter.reset()
                gate.reset()
                await ws.send_json({"sign": None, "confidence": 0.0, "state": "idle"})
                continue

            if kind == "config":
                if "threshold" in msg:
                    gate.cfg.confidence_threshold = float(msg["threshold"])
                if "k" in msg:
                    gate.cfg.consecutive_k = int(msg["k"])
                if "cooldown" in msg:
                    gate.cfg.cooldown_s = float(msg["cooldown"])
                await ws.send_json({"state": "idle", "sign": None, "confidence": 0.0,
                                    "config_ack": True})
                continue

            raw = msg.get("frame")
            if raw is None or len(raw) != N_FEATURES:
                await ws.send_json({"error": f"frame must have {N_FEATURES} values"})
                continue

            frame = normalise_frame(np.asarray(raw, dtype=np.float32))
            segment = segmenter.push(frame)

            if not RECOGNISER.ready:
                await ws.send_json(
                    {"sign": None, "confidence": 0.0, "state": segmenter.state.value,
                     "warning": "no model loaded"}
                )
                continue

            if segment is None:
                # Exactly one reply per frame: clients read in lock step, so
                # skipping a reply here would hang them.
                await ws.send_json(
                    {"sign": None, "confidence": 0.0, "state": segmenter.state.value}
                )
                continue

            # A sign just ended: classify the whole segment.
            # segment.frames came out of the segmenter already normalised.
            label, conf, probs = RECOGNISER.predict(segment.frames, normalised=True)
            decision = gate.update(label, conf)
            await ws.send_json(
                {
                    "sign": decision.sign,
                    "confidence": decision.confidence,
                    "state": decision.state,
                    "emitted": decision.emitted,
                    "reason": segment.reason,
                    "top": _top_k(probs, 3),
                    "frames": int(segment.frames.shape[0]),
                }
            )
    except WebSocketDisconnect:
        return
    except Exception as exc:  # pragma: no cover - defensive, keeps the socket honest
        try:
            await ws.send_json({"error": str(exc)})
        except Exception:
            pass


@app.get("/")
def root() -> dict:
    return {
        "name": "MediSign",
        "docs": "/docs",
        "note": "Landmarks only. No video or image data is received or stored.",
        "data_dir": str(LANDMARK_DIR.parent),
    }