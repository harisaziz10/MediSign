"""Step 4.2: how fast is it on *this* machine?

Measures three things separately, because they fail for different reasons:
  * MediaPipe landmark extraction fps (webcam loop)
  * model inference latency per clip (ONNX / PyTorch)
  * end-to-end: normalise + resample + model

    python scripts/benchmark_fps.py --clips 200
    python scripts/benchmark_fps.py --webcam --seconds 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

import _path  # noqa: F401

from medisign.config import N_FEATURES, REPORT_DIR, SEQ_LEN
from medisign.inference import Recogniser


def bench_model(n: int) -> dict:
    rec = Recogniser()
    if not rec.ready:
        print("no trained model found - skipping inference benchmark")
        return {}
    rng = np.random.default_rng(0)
    clip = rng.normal(0, 0.3, size=(60, N_FEATURES)).astype(np.float32)
    rec.predict(clip)  # warm up

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        rec.predict(clip)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    out = {
        "backend": rec.backend,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": times[int(0.95 * len(times)) - 1],
        "max_ms": times[-1],
        "throughput_clips_per_s": 1000.0 / statistics.mean(times),
    }
    print(f"\nmodel ({rec.backend}) over {n} clips of ({SEQ_LEN}, {N_FEATURES}):")
    print(f"  mean {out['mean_ms']:.2f} ms   median {out['median_ms']:.2f} ms   p95 {out['p95_ms']:.2f} ms")
    return out


def bench_webcam(seconds: float) -> dict:
    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        print("opencv/mediapipe missing - skipping webcam benchmark")
        return {}

    from medisign.landmarks import FrameLandmarks, points_to_vector

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("could not open the webcam")
        return {}

    frame_times = []
    with mp.solutions.holistic.Holistic(model_complexity=1) as holistic:
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            def arr(lms, n):
                return None if lms is None else np.array(
                    [[p.x, p.y, p.z] for p in lms.landmark[:n]], dtype=np.float32
                )

            points_to_vector(
                FrameLandmarks(
                    arr(res.pose_landmarks, 33),
                    arr(res.left_hand_landmarks, 21),
                    arr(res.right_hand_landmarks, 21),
                )
            )
            frame_times.append((time.perf_counter() - t0) * 1000.0)
    cap.release()

    if not frame_times:
        return {}
    out = {
        "frames": len(frame_times),
        "mean_ms": statistics.mean(frame_times),
        "fps": 1000.0 / statistics.mean(frame_times),
    }
    print(f"\nwebcam + MediaPipe: {out['fps']:.1f} fps ({out['mean_ms']:.1f} ms/frame)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    result = {"model": bench_model(args.clips)}
    if args.webcam:
        result["webcam"] = bench_webcam(args.seconds)

    out = REPORT_DIR / "benchmark.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwritten: {out}")
    print("Quote these numbers with the machine they were measured on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
