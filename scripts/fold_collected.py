"""Fold clips recorded on the web Record page into the training index.

    python scripts/fold_collected.py
    python scripts/fold_collected.py --include-feedback    # also the Translate-page corrections

Why this exists: the Record page saves RAW landmark frames (about 60 frames, not
normalised) under data/own/collected/. Nothing else reads that folder, so those
clips never reached training. This script does for them what the extraction
script does for WLASL videos: normalise, resample to exactly 30 frames, save under
data/landmarks/own/, and add a row to data/landmarks/metadata.csv.

Safe to run repeatedly: rows it added earlier are replaced, WLASL rows and
rows from scripts/record_own_data.py are left alone. It never touches the raw
files in data/own/collected/ and never needs MediaPipe or a camera.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

import _path  # noqa: F401

from medisign.config import (
    LANDMARK_DIR,
    METADATA_CSV,
    N_FEATURES,
    OWN_DIR,
    SEQ_LEN,
    all_labels,
)
from medisign.dataset import METADATA_FIELDS, write_metadata
from medisign.normalise import normalise_clip
from medisign.segment import resample

OUT_DIR = LANDMARK_DIR / "own"
FOLDED_SOURCE = "own"  # same source tag the CLI recorder uses
FOLDED_PREFIX = "web_"  # lets us find and replace our own earlier rows


def _read_rows() -> list[dict]:
    if not METADATA_CSV.exists():
        return []
    with METADATA_CSV.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fold_dir(src_dir, prefix_tag: str, signer_override: str | None, valid: set[str]):
    rows, skipped = [], []
    for meta_path in sorted(src_dir.glob("*.json")):
        npy_path = meta_path.with_suffix(".npy")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            skipped.append((meta_path.name, "unreadable metadata"))
            continue
        label = meta.get("label")
        if label not in valid:
            skipped.append((meta_path.name, f"label '{label}' is not in the vocabulary"))
            continue
        if not npy_path.exists():
            skipped.append((meta_path.name, "missing .npy"))
            continue

        raw = np.load(npy_path).astype(np.float32)
        if raw.ndim != 2 or raw.shape[1] != N_FEATURES or raw.shape[0] < 10:
            skipped.append((meta_path.name, f"bad shape {raw.shape}"))
            continue
        if label != "idle" and not np.any(raw[:, -2:] > 0.5):
            skipped.append((meta_path.name, "no hands detected in any frame"))
            continue

        clip = resample(normalise_clip(raw), SEQ_LEN)
        clip_id = f"{FOLDED_PREFIX}{prefix_tag}{meta.get('clip_id', meta_path.stem)}"
        dest = OUT_DIR / f"{clip_id}.npy"
        np.save(dest, clip)
        rows.append(
            {
                "clip_id": clip_id,
                "label": label,
                "signer_id": signer_override or meta.get("signer_id") or "anon",
                "source": FOLDED_SOURCE,
                "split_hint": "own",
                "path": str(dest),
                "n_frames_original": int(raw.shape[0]),
                "video_id": "",
            }
        )
    return rows, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-feedback", action="store_true",
                    help="also fold data/own/feedback (clips corrected on the Translate page)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = set(all_labels())

    new_rows, skipped = _fold_dir(OWN_DIR / "collected", "", None, valid)
    if args.include_feedback:
        fb_rows, fb_skipped = _fold_dir(OWN_DIR / "feedback", "fb_", "feedback", valid)
        new_rows += fb_rows
        skipped += fb_skipped

    kept = [r for r in _read_rows() if not str(r.get("clip_id", "")).startswith(FOLDED_PREFIX)]
    if not kept and not METADATA_CSV.exists():
        print("note: no metadata.csv yet - only your own clips will be indexed. "
              "Run extract_wlasl_landmarks.py for the WLASL clips too.")
    write_metadata(kept + new_rows)

    print(f"folded {len(new_rows)} clips, skipped {len(skipped)}")
    for name, why in skipped[:15]:
        print(f"  skipped {name}: {why}")
    if len(skipped) > 15:
        print(f"  ... and {len(skipped) - 15} more")

    per: dict[str, dict] = {}
    for r in new_rows:
        d = per.setdefault(r["label"], {"n": 0, "signers": set()})
        d["n"] += 1
        d["signers"].add(r["signer_id"])
    if per:
        print(f"\n{'sign':<16}{'own clips':>10}{'signers':>9}")
        for label in sorted(per):
            print(f"{label:<16}{per[label]['n']:>10}{len(per[label]['signers']):>9}")
    print(f"\nmetadata.csv now has {len(kept) + len(new_rows)} rows "
          f"({len(kept)} existing + {len(new_rows)} from the Record page).")
    print("Next: python scripts/train.py --model cnn1d --own-in-train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
