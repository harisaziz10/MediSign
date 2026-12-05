"""Step 1.1 check: does this machine have what MediSign needs?

Run this first. It prints versions, opens the webcam, and shows the live
landmark shapes so you can confirm (33, 3), (21, 3), (21, 3) before anything
else is built on top.

    python scripts/check_env.py            # versions only
    python scripts/check_env.py --webcam   # also open the camera for ~5 s
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys

import _path  # noqa: F401

PACKAGES = [
    "numpy",
    "pandas",
    "cv2",
    "mediapipe",
    "sklearn",
    "torch",
    "onnxruntime",
    "fastapi",
    "uvicorn",
    "matplotlib",
    "pytest",
]


def check_versions() -> list[str]:
    print(f"Python   {sys.version.split()[0]}  ({platform.platform()})")
    missing = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "?")
            print(f"  ok   {name:<14} {version}")
        except Exception as exc:
            missing.append(name)
            print(f"  MISS {name:<14} ({exc.__class__.__name__})")
    return missing


def check_webcam(seconds: float = 5.0) -> None:
    import time

    import cv2
    import mediapipe as mp
    import numpy as np

    from medisign.config import N_FEATURES
    from medisign.landmarks import FrameLandmarks, points_to_vector

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\nWebcam: could NOT open camera 0. Check permissions / another app using it.")
        return

    mp_holistic = mp.solutions.holistic
    print("\nWebcam: open. Press q to stop early.")
    start = time.time()
    frames = 0
    with mp_holistic.Holistic(
        model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while time.time() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            def arr(lms, n):
                if lms is None:
                    return None
                return np.array([[p.x, p.y, p.z] for p in lms.landmark[:n]], dtype=np.float32)

            fl = FrameLandmarks(
                pose=arr(res.pose_landmarks, 33),
                left_hand=arr(res.left_hand_landmarks, 21),
                right_hand=arr(res.right_hand_landmarks, 21),
            )
            vec = points_to_vector(fl)
            if frames % 10 == 0:
                print(
                    f"  pose {None if fl.pose is None else fl.pose.shape}  "
                    f"left {None if fl.left_hand is None else fl.left_hand.shape}  "
                    f"right {None if fl.right_hand is None else fl.right_hand.shape}  "
                    f"-> vector {vec.shape} (expected ({N_FEATURES},))"
                )
            cv2.imshow("MediSign env check - press q", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    fps = frames / max(time.time() - start, 1e-6)
    print(f"Webcam: {frames} frames, about {fps:.1f} fps")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--webcam", action="store_true", help="also test the camera")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    missing = check_versions()
    if args.webcam:
        if {"cv2", "mediapipe"} & set(missing):
            print("\nSkipping webcam test: opencv/mediapipe missing.")
        else:
            check_webcam(args.seconds)

    if missing:
        print(f"\nMissing: {', '.join(missing)}\n  pip install -r requirements.txt")
        return 1
    print("\nEnvironment looks fine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
