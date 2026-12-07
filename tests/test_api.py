"""Backend tests driven by recorded landmark streams - no camera needed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from backend.app import app  # noqa: E402
from medisign.config import N_FEATURES  # noqa: E402

from test_pipeline import make_frame  # noqa: E402

client = TestClient(app)


def synthetic_stream(n_still: int = 10, n_move: int = 25, seed: int = 0) -> list[list[float]]:
    """Still frames, then a burst of hand movement, then still again."""
    rng = np.random.default_rng(seed)
    base = make_frame(seed=seed)
    frames = [base.copy() for _ in range(n_still)]
    for _ in range(n_move):
        f = base.copy()
        f[99:225] += rng.normal(0, 0.03, size=126).astype(np.float32)
        frames.append(f)
    frames += [base.copy() for _ in range(n_still)]
    return [f.tolist() for f in frames]


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["n_features"] == N_FEATURES
    assert body["seq_len"] == 30


def test_signs_listing():
    signs = client.get("/signs").json()
    assert len(signs) >= 10
    assert {"name", "category", "description", "examples"} <= set(signs[0])


def test_config_endpoint_exposes_tunables():
    cfg = client.get("/config").json()
    assert 0 < cfg["smoothing"]["confidence_threshold"] <= 1
    assert cfg["segment"]["min_frames"] >= 1


def test_reference_returns_drawable_frames():
    body = client.get("/reference/water").json()
    assert body["n_points"] == 75
    assert len(body["frames"]) == body["n_frames"]
    assert len(body["frames"][0]) == 75
    assert len(body["frames"][0][0]) == 3


def test_reference_unknown_sign_is_404():
    assert client.get("/reference/definitely-not-a-sign").status_code == 404


def test_collect_requires_consent():
    res = client.post(
        "/collect",
        json={"frames": synthetic_stream(2, 4), "label": "idle", "signer_id": "T01", "consent": False},
    )
    assert res.status_code == 403


def test_collect_round_trip(tmp_path_factory):
    frames = synthetic_stream(2, 6)
    saved = client.post(
        "/collect",
        json={"frames": frames, "label": "idle", "signer_id": "TEST_SIGNER", "consent": True},
    ).json()
    assert saved["frames"] == len(frames)

    listed = client.get("/collect", params={"signer_id": "TEST_SIGNER"}).json()
    assert any(r["clip_id"] == saved["saved"] for r in listed)

    assert client.delete(f"/collect/{saved['saved']}").status_code == 200
    assert not any(
        r["clip_id"] == saved["saved"]
        for r in client.get("/collect", params={"signer_id": "TEST_SIGNER"}).json()
    )


def test_feedback_requires_label_and_consent():
    frames = synthetic_stream(2, 4)
    assert client.post("/feedback", json={"frames": frames, "consent": False}).status_code == 403
    assert (
        client.post("/feedback", json={"frames": frames, "consent": True}).status_code == 400
    )


def test_bad_frame_width_rejected():
    res = client.post(
        "/recognize", json={"frames": [[0.0] * 10, [0.0] * 10]}
    )
    assert res.status_code in (400, 503)


def test_websocket_reports_state_for_a_recorded_stream():
    frames = synthetic_stream()
    with client.websocket_connect("/ws/recognize") as ws:
        states = []
        for frame in frames:
            ws.send_json({"type": "frame", "frame": frame})
            states.append(ws.receive_json())
    assert states, "the socket produced no messages"
    assert all("state" in s or "warning" in s or "error" in s for s in states)
    assert {s.get("state") for s in states} <= {"idle", "signing", "result", None}


def test_websocket_reset_and_config():
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_json({"type": "reset"})
        assert ws.receive_json()["state"] == "idle"
        ws.send_json({"type": "config", "threshold": 0.5, "k": 2})
        assert ws.receive_json()["config_ack"] is True


def test_websocket_rejects_a_wrong_width_frame():
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_json({"type": "frame", "frame": [0.0] * 5})
        assert "error" in ws.receive_json()


@pytest.mark.skipif(
    not __import__("backend.app", fromlist=["RECOGNISER"]).RECOGNISER.ready,
    reason="no trained model available",
)
def test_recognize_once_with_a_model():
    body = client.post("/recognize", json={"frames": synthetic_stream()}).json()
    assert body["sign"]
    assert 0.0 <= body["confidence"] <= 1.0


# --------------------------------------------------------------------------
# Regression tests for the live Translate path
# --------------------------------------------------------------------------

class _StubRecogniser:
    """Always answers 'water' at 95%, and records what it was given."""

    ready = True
    backend = "stub"
    labels = ["water", "idle"]

    def __init__(self) -> None:
        self.calls: list[tuple[int, bool]] = []

    def predict(self, frames, normalised: bool = False):
        self.calls.append((len(frames), normalised))
        return "water", 0.95, np.array([0.95, 0.05], dtype=np.float32)


def test_one_finished_sign_produces_a_result(monkeypatch):
    """A single sign must reach state 'result' (the gate used to need 4 in a row)."""
    import backend.app as backend_app

    stub = _StubRecogniser()
    monkeypatch.setattr(backend_app, "RECOGNISER", stub)

    results = []
    with client.websocket_connect("/ws/recognize") as ws:
        for frame in synthetic_stream():
            ws.send_json({"type": "frame", "frame": frame})
            results.append(ws.receive_json())

    emitted = [r for r in results if r.get("state") == "result"]
    assert len(emitted) == 1, [r.get("state") for r in results]
    assert emitted[0]["sign"] == "water"
    assert emitted[0]["emitted"] is True


def test_live_segments_are_not_normalised_twice(monkeypatch):
    import backend.app as backend_app

    stub = _StubRecogniser()
    monkeypatch.setattr(backend_app, "RECOGNISER", stub)

    with client.websocket_connect("/ws/recognize") as ws:
        for frame in synthetic_stream():
            ws.send_json({"type": "frame", "frame": frame})
            ws.receive_json()

    assert stub.calls, "the segmenter never produced a sign"
    assert all(normalised for _, normalised in stub.calls)


def test_preprocess_accepts_already_normalised_frames():
    from medisign.inference import Recogniser
    from medisign.normalise import normalise_clip

    raw = np.asarray(synthetic_stream(), dtype=np.float32)
    rec = Recogniser()
    via_raw = rec.preprocess(raw)
    via_normalised = rec.preprocess(normalise_clip(raw), normalised=True)
    assert np.allclose(via_raw, via_normalised)

    # And prove the bug being guarded against: normalising twice changes the data.
    twice = rec.preprocess(normalise_clip(raw), normalised=False)
    assert not np.allclose(via_raw, twice)