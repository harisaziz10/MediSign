"""Tests for the parts that silently break everything if they are wrong.

Shape, translation invariance, scale invariance, missing hands, resampling,
augmentation sanity, smoothing behaviour and the segmenter's state machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medisign.augment import augment_clip, mirror_clip  # noqa: E402
from medisign.config import (  # noqa: E402
    LEFT_HAND_SLICE,
    LEFT_SHOULDER,
    N_COORDS,
    N_FEATURES,
    N_HAND,
    N_POINTS,
    N_POSE,
    RIGHT_HAND_SLICE,
    RIGHT_SHOULDER,
    SEQ_LEN,
    SegmentConfig,
    SmoothingConfig,
)
from medisign.landmarks import FrameLandmarks, points_to_vector, vector_to_points  # noqa: E402
from medisign.normalise import normalise_clip, normalise_frame  # noqa: E402
from medisign.segment import LiveSegmenter, State, motion_energy, resample  # noqa: E402
from medisign.smoothing import PredictionGate  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def make_frame(offset=(0.0, 0.0, 0.0), scale=1.0, hands=(True, True), seed=0) -> np.ndarray:
    """A plausible raw frame: a body with optional hands, shifted and scaled."""
    rng = np.random.default_rng(seed)
    pose = rng.normal(0.5, 0.05, size=(N_POSE, N_COORDS)).astype(np.float32)
    pose[LEFT_SHOULDER] = (0.4, 0.5, 0.0)
    pose[RIGHT_SHOULDER] = (0.6, 0.5, 0.0)
    left = rng.normal(0.35, 0.02, size=(N_HAND, N_COORDS)).astype(np.float32)
    right = rng.normal(0.65, 0.02, size=(N_HAND, N_COORDS)).astype(np.float32)

    def transform(a):
        return (a * scale + np.asarray(offset, dtype=np.float32)).astype(np.float32)

    return points_to_vector(
        FrameLandmarks(
            pose=transform(pose),
            left_hand=transform(left) if hands[0] else None,
            right_hand=transform(right) if hands[1] else None,
        )
    )


# --------------------------------------------------------------------------
# landmarks
# --------------------------------------------------------------------------

def test_vector_has_exactly_227_values():
    assert make_frame().shape == (N_FEATURES,)
    assert N_FEATURES == N_POINTS * N_COORDS + 2 == 227


def test_flags_follow_hand_presence():
    both = make_frame(hands=(True, True))
    left_only = make_frame(hands=(True, False))
    none = make_frame(hands=(False, False))
    assert (both[-2], both[-1]) == (1.0, 1.0)
    assert (left_only[-2], left_only[-1]) == (1.0, 0.0)
    assert (none[-2], none[-1]) == (0.0, 0.0)


def test_missing_hand_block_is_zero():
    vec = make_frame(hands=(True, False))
    _, _, right = vector_to_points(vec)
    assert np.allclose(right, 0.0)


def test_round_trip_points():
    frame = FrameLandmarks(
        pose=np.ones((N_POSE, 3), dtype=np.float32),
        left_hand=np.full((N_HAND, 3), 2.0, dtype=np.float32),
        right_hand=None,
    )
    pose, left, right = vector_to_points(points_to_vector(frame))
    assert np.allclose(pose, 1.0)
    assert np.allclose(left, 2.0)
    assert np.allclose(right, 0.0)


def test_bad_shape_rejected():
    with pytest.raises(ValueError):
        FrameLandmarks(pose=np.zeros((10, 3), dtype=np.float32))


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------

def test_normalisation_is_translation_invariant():
    a = normalise_frame(make_frame(offset=(0.0, 0.0, 0.0)))
    b = normalise_frame(make_frame(offset=(0.3, -0.2, 0.1)))
    assert np.allclose(a, b, atol=1e-5)


def test_normalisation_is_scale_invariant():
    a = normalise_frame(make_frame(scale=1.0))
    b = normalise_frame(make_frame(scale=2.0))
    assert np.allclose(a, b, atol=1e-4)


def test_normalised_shoulders_are_fixed():
    out = normalise_frame(make_frame())
    pose, _, _ = vector_to_points(out)
    midpoint = (pose[LEFT_SHOULDER] + pose[RIGHT_SHOULDER]) / 2
    width = float(np.linalg.norm(pose[LEFT_SHOULDER] - pose[RIGHT_SHOULDER]))
    assert np.allclose(midpoint, 0.0, atol=1e-5)
    assert width == pytest.approx(1.0, abs=1e-4)


def test_normalisation_keeps_flags_and_missing_hands():
    out = normalise_frame(make_frame(hands=(False, True)))
    assert (out[-2], out[-1]) == (0.0, 1.0)
    assert np.allclose(out[LEFT_HAND_SLICE.start * 3 : LEFT_HAND_SLICE.stop * 3], 0.0)
    assert not np.allclose(out[RIGHT_HAND_SLICE.start * 3 : RIGHT_HAND_SLICE.stop * 3], 0.0)


def test_normalise_clip_shape():
    clip = np.stack([make_frame(seed=i) for i in range(7)])
    assert normalise_clip(clip).shape == (7, N_FEATURES)


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------

@pytest.mark.parametrize("length", [1, 2, 5, 29, 30, 31, 200])
def test_resample_always_gives_seq_len(length):
    clip = np.stack([make_frame(seed=i) for i in range(length)])
    assert resample(clip).shape == (SEQ_LEN, N_FEATURES)


def test_resample_keeps_endpoints():
    clip = np.stack([make_frame(seed=i) for i in range(11)])
    out = resample(clip, SEQ_LEN)
    assert np.allclose(out[0], clip[0], atol=1e-5)
    assert np.allclose(out[-1], clip[-1], atol=1e-5)


def test_resample_keeps_flags_binary():
    clip = np.stack(
        [make_frame(hands=(i % 2 == 0, True), seed=i) for i in range(9)]
    )
    out = resample(clip, SEQ_LEN)
    assert set(np.unique(out[:, -2:]).tolist()) <= {0.0, 1.0}


def test_resample_empty_clip():
    out = resample(np.zeros((0, N_FEATURES), dtype=np.float32))
    assert out.shape == (SEQ_LEN, N_FEATURES)


# --------------------------------------------------------------------------
# augmentation
# --------------------------------------------------------------------------

def test_augment_keeps_shape_and_is_finite():
    rng = np.random.default_rng(0)
    clip = resample(normalise_clip(np.stack([make_frame(seed=i) for i in range(20)])))
    out = augment_clip(clip, rng)
    assert out.shape == (SEQ_LEN, N_FEATURES)
    assert np.isfinite(out).all()


def test_mirror_swaps_the_hands():
    clip = resample(normalise_clip(np.stack([make_frame(hands=(True, False), seed=i) for i in range(5)])))
    flipped = mirror_clip(clip)
    assert np.allclose(flipped[:, -2], 0.0)
    assert np.allclose(flipped[:, -1], 1.0)


def test_mirror_twice_is_identity():
    clip = resample(normalise_clip(np.stack([make_frame(seed=i) for i in range(5)])))
    assert np.allclose(mirror_clip(mirror_clip(clip)), clip, atol=1e-5)


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------

def test_motion_energy_is_zero_for_a_still_clip():
    still = np.repeat(make_frame()[None, :], 10, axis=0)
    assert np.allclose(motion_energy(still), 0.0)


def test_segmenter_emits_after_motion_then_stillness():
    seg = LiveSegmenter(SegmentConfig(min_frames=4, stop_frames=3, motion_start=0.001, motion_stop=0.0005))
    rng = np.random.default_rng(1)
    base = normalise_frame(make_frame())

    emitted = None
    for i in range(20):  # moving
        frame = base.copy()
        frame[99:225] += rng.normal(0, 0.05, size=126).astype(np.float32)
        emitted = seg.push(frame) or emitted
    assert seg.state is State.SIGNING

    for _ in range(6):  # still
        out = seg.push(base)
        if out is not None:
            emitted = out
    assert emitted is not None
    assert emitted.frames.shape[1] == N_FEATURES
    assert seg.state is State.IDLE


def test_segmenter_ignores_short_twitches():
    seg = LiveSegmenter(SegmentConfig(min_frames=20, stop_frames=2, motion_start=0.001, motion_stop=0.0005))
    rng = np.random.default_rng(2)
    base = normalise_frame(make_frame())
    results = []
    for _ in range(3):
        frame = base.copy()
        frame[99:225] += rng.normal(0, 0.05, size=126).astype(np.float32)
        results.append(seg.push(frame))
    for _ in range(4):
        results.append(seg.push(base))
    assert all(r is None for r in results)


# --------------------------------------------------------------------------
# smoothing
# --------------------------------------------------------------------------

def test_gate_needs_k_agreeing_frames():
    gate = PredictionGate(SmoothingConfig(confidence_threshold=0.8, consecutive_k=3, cooldown_s=0.0))
    assert gate.update("water", 0.9, now=0.0).state == "signing"
    assert gate.update("water", 0.9, now=0.1).state == "signing"
    out = gate.update("water", 0.9, now=0.2)
    assert out.state == "result" and out.sign == "water" and out.emitted


def test_gate_ignores_low_confidence_and_idle():
    gate = PredictionGate(SmoothingConfig(confidence_threshold=0.8, consecutive_k=2, cooldown_s=0.0))
    assert gate.update("water", 0.4, now=0.0).state == "idle"
    assert gate.update("idle", 0.99, now=0.1).state == "idle"


def test_gate_resets_streak_on_a_different_label():
    gate = PredictionGate(SmoothingConfig(confidence_threshold=0.5, consecutive_k=3, cooldown_s=0.0))
    gate.update("water", 0.9, now=0.0)
    gate.update("water", 0.9, now=0.1)
    gate.update("help", 0.9, now=0.2)
    assert gate.update("help", 0.9, now=0.3).state == "signing"


def test_gate_respects_the_cooldown():
    gate = PredictionGate(SmoothingConfig(confidence_threshold=0.5, consecutive_k=1, cooldown_s=1.0))
    assert gate.update("water", 0.9, now=0.0).emitted
    assert not gate.update("water", 0.9, now=0.3).emitted
    assert gate.update("water", 0.9, now=1.5).emitted
