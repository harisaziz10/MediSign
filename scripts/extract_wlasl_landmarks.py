"""Step 1.3: video -> (30, 227) landmark clip.

For every downloaded video: trim to frame_start/frame_end, run MediaPipe
Holistic, build raw 227-vectors, normalise, resample to 30 frames, save as
.npy, and append a row to metadata.csv with the signer id.

    python scripts/extract_wlasl_landmarks.py
    python scripts/extract_wlasl_landmarks.py --limit 10 --overwrite
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import _path  # noqa: F401

from medisign.config import (
    LANDMARK_DIR,
    N_FEATURES,
    REPORT_DIR,
    SEQ_LEN,
)
from medisign.dataset import write_metadata
from medisign.landmarks import FrameLandmarks, points_to_vector
from medisign.normalise import normalise_clip
from medisign.segment import resample


def _to_array(landmark_list, n: int):
    if landmark_list is None:
        return None
    pts = landmark_list.landmark[:n]
    if not pts:
        return None
    return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)


def extract_video(path, holistic, frame_start: int = 1, frame_end: int = -1) -> np.ndarray:
    """Run MediaPipe over one video and return the raw (T, 227) clip."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index < frame_start:
            continue
        if frame_end > 0 and index > frame_end:
            break
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        fl = FrameLandmarks(
            pose=_to_array(res.pose_landmarks, 33),
            left_hand=_to_array(res.left_hand_landmarks, 21),
            right_hand=_to_array(res.right_hand_landmarks, 21),
        )
        frames.append(points_to_vector(fl))
    cap.release()
    if not frames:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    return np.stack(frames).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--min-frames", type=int, default=8)
    args = ap.parse_args()

    report_path = REPORT_DIR / "download_report.json"
    if not report_path.exists():
        raise SystemExit("Run scripts/download_wlasl.py first (no download_report.json).")
    entries = [
        r
        for r in json.loads(report_path.read_text(encoding="utf-8"))
        if r["status"] in ("ok", "cached") and r.get("path")
    ]
    if args.limit:
        entries = entries[: args.limit]
    print(f"{len(entries)} videos to process")

    import mediapipe as mp

    rows: list[dict] = []
    skipped: list[dict] = []
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for i, entry in enumerate(entries, 1):
            gloss = entry["gloss"]
            out_dir = LANDMARK_DIR / gloss.replace(" ", "_")
            out_dir.mkdir(parents=True, exist_ok=True)
            clip_id = f"wlasl_{gloss.replace(' ', '_')}_{entry['video_id']}"
            dest = out_dir / f"{clip_id}.npy"

            if dest.exists() and not args.overwrite:
                rows.append(_row(clip_id, gloss, entry, dest, SEQ_LEN))
                continue

            raw = extract_video(
                entry["path"], holistic, entry.get("frame_start", 1), entry.get("frame_end", -1)
            )
            if raw.shape[0] < args.min_frames:
                skipped.append({**entry, "reason": f"only {raw.shape[0]} frames"})
                continue
            if not np.any(raw[:, -2:] > 0.5):
                skipped.append({**entry, "reason": "no hands detected in any frame"})
                continue

            clip = resample(normalise_clip(raw), SEQ_LEN)
            assert clip.shape == (SEQ_LEN, N_FEATURES), clip.shape
            np.save(dest, clip)
            rows.append(_row(clip_id, gloss, entry, dest, raw.shape[0]))

            if i % 10 == 0 or i == len(entries):
                print(f"  {i}/{len(entries)}  kept {len(rows)}  skipped {len(skipped)}")

    # fold in any own-recorded clips that already have their own metadata
    own_meta = LANDMARK_DIR.parent / "own" / "own_metadata.json"
    if own_meta.exists():
        for r in json.loads(own_meta.read_text(encoding="utf-8")):
            rows.append(r)
        print(f"added {len(rows)} rows including own recordings")

    write_metadata(rows)
    (REPORT_DIR / "extraction_skipped.json").write_text(
        json.dumps(skipped, indent=2), encoding="utf-8"
    )

    print(f"\nwrote {len(rows)} clips to metadata.csv, skipped {len(skipped)}")
    print("\nvideos and signers per word:")
    per: dict[str, dict] = {}
    for r in rows:
        d = per.setdefault(r["label"], {"n": 0, "signers": set()})
        d["n"] += 1
        d["signers"].add(r["signer_id"])
    print(f"{'sign':<16}{'clips':>7}{'signers':>9}")
    for label in sorted(per):
        print(f"{label:<16}{per[label]['n']:>7}{len(per[label]['signers']):>9}")
    return 0


def _row(clip_id, gloss, entry, dest, n_frames) -> dict:
    return {
        "clip_id": clip_id,
        "label": gloss,
        "signer_id": f"wlasl_{entry['signer_id']}",
        "source": "wlasl",
        "split_hint": entry.get("split", ""),
        "path": str(dest),
        "n_frames_original": n_frames,
        "video_id": entry["video_id"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
