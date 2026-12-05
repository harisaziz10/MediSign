"""Step 2.2: record our own clips - the idle class and the unseen-signer test set.

WLASL has no "no sign" class and its official split is not signer-independent,
so we record both ourselves. Landmarks only: no video, no image, no face data
is ever written to disk.

    python scripts/record_own_data.py --signer S01 --label idle --takes 20
    python scripts/record_own_data.py --signer S01 --label water --takes 5
    python scripts/record_own_data.py --signer S01 --list
    python scripts/record_own_data.py --signer S01 --delete own_S01_water_3

Consent: the script refuses to record until the signer confirms. Say out loud
what is stored (landmark coordinates, a signer code, a label) and what is not
(any image of them).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np

import _path  # noqa: F401

from medisign.config import IDLE_LABEL, N_FEATURES, OWN_DIR, SEQ_LEN, SIGNS
from medisign.landmarks import FrameLandmarks, points_to_vector
from medisign.normalise import normalise_clip
from medisign.segment import resample

META = OWN_DIR / "own_metadata.json"


def load_meta() -> list[dict]:
    return json.loads(META.read_text(encoding="utf-8")) if META.exists() else []


def save_meta(rows: list[dict]) -> None:
    META.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def consent(signer: str) -> bool:
    print(
        "\nConsent\n"
        "-------\n"
        f"Signer code: {signer}\n"
        "We store: 75 landmark coordinates per frame, the sign label, the signer code,\n"
        "          and the date. Nothing else.\n"
        "We do NOT store: video, images, audio, face landmarks, or your name.\n"
        "You can ask for your clips to be deleted at any time (--delete).\n"
    )
    return input("Type 'yes' to confirm consent: ").strip().lower() == "yes"


def record_take(cap, holistic, seconds: float, countdown: int, label: str, take: int) -> np.ndarray:
    import time

    import cv2

    for n in range(countdown, 0, -1):
        t0 = time.time()
        while time.time() - t0 < 1.0:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.putText(frame, f"{label}  take {take}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, str(n), (frame.shape[1] // 2 - 20, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 200, 255), 5)
            cv2.imshow("MediSign recorder", frame)
            cv2.waitKey(1)

    frames: list[np.ndarray] = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        def arr(lms, n):
            if lms is None:
                return None
            return np.array([[p.x, p.y, p.z] for p in lms.landmark[:n]], dtype=np.float32)

        frames.append(
            points_to_vector(
                FrameLandmarks(
                    pose=arr(res.pose_landmarks, 33),
                    left_hand=arr(res.left_hand_landmarks, 21),
                    right_hand=arr(res.right_hand_landmarks, 21),
                )
            )
        )
        cv2.putText(frame, "RECORDING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("MediSign recorder", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if not frames:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    return np.stack(frames).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--signer", required=True, help="anonymous code, e.g. S01")
    ap.add_argument("--label", default=IDLE_LABEL, help=f"one of: {', '.join(SIGNS)} or idle")
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--list", action="store_true", help="list this signer's clips and exit")
    ap.add_argument("--delete", default=None, help="delete one clip_id and exit")
    args = ap.parse_args()

    rows = load_meta()

    if args.list:
        mine = [r for r in rows if r["signer_id"] == args.signer]
        print(f"{len(mine)} clips for {args.signer}")
        for r in mine:
            print(f"  {r['clip_id']:<34} {r['label']}")
        return 0

    if args.delete:
        keep = []
        for r in rows:
            if r["clip_id"] == args.delete:
                p = OWN_DIR / f"{r['clip_id']}.npy"
                p.unlink(missing_ok=True)
                print(f"deleted {r['clip_id']}")
            else:
                keep.append(r)
        save_meta(keep)
        return 0

    if args.label not in SIGNS and args.label != IDLE_LABEL:
        raise SystemExit(f"unknown label '{args.label}'")
    if not consent(args.signer):
        print("No consent given - nothing recorded.")
        return 1

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("could not open the webcam")

    existing = sum(1 for r in rows if r["signer_id"] == args.signer and r["label"] == args.label)
    saved = 0
    with mp.solutions.holistic.Holistic(
        model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        for take in range(existing, existing + args.takes):
            raw = record_take(cap, holistic, args.seconds, args.countdown, args.label, take)
            if raw.shape[0] < 8:
                print(f"  take {take}: too few frames, skipped")
                continue
            clip = resample(normalise_clip(raw), SEQ_LEN)
            clip_id = f"own_{args.signer}_{args.label.replace(' ', '_')}_{take}"
            np.save(OWN_DIR / f"{clip_id}.npy", clip)
            rows.append(
                {
                    "clip_id": clip_id,
                    "label": args.label,
                    "signer_id": args.signer,
                    "source": "own",
                    "split_hint": "own-test",
                    "path": str(OWN_DIR / f"{clip_id}.npy"),
                    "n_frames_original": int(raw.shape[0]),
                    "video_id": "",
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            saved += 1
            print(f"  take {take}: saved {clip_id}")

    cap.release()
    cv2.destroyAllWindows()
    save_meta(rows)
    print(f"\n{saved} clips saved to {OWN_DIR}")
    print("Re-run scripts/extract_wlasl_landmarks.py to fold them into metadata.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
