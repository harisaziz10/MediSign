"""Add the clips you recorded on the web Record page to the training data.

Why this script exists
----------------------
The Record page saves each take as a RAW landmark clip in data/own/collected/
(one .npy and one .json per clip). Training reads data/landmarks/metadata.csv,
and it expects every clip to be normalised and resampled to exactly (30, 227).
Nothing connected the two, so recordings made on the web page never reached the
model. This script does the missing step, using the SAME normalise + resample
code the live recogniser uses, so training and live use see identical data.

    python scripts/ingest_collected.py --dry-run    # see what would happen
    python scripts/ingest_collected.py              # convert and add to metadata.csv

Run it AFTER scripts/extract_wlasl_landmarks.py. That script rewrites
metadata.csv from scratch, so re-running it removes these rows; just run this
script again afterwards. It is safe to run as many times as you like: clips are
matched by id, never duplicated, and metadata.csv is backed up first.

Clips that are skipped (not deleted) are listed with the reason.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict

import numpy as np

import _path  # noqa: F401

from medisign.config import (
    IDLE_LABEL,
    LANDMARK_DIR,
    METADATA_CSV,
    N_FEATURES,
    OWN_DIR,
    SEQ_LEN,
    SIGNS,
)
from medisign.dataset import write_metadata
from medisign.normalise import normalise_clip
from medisign.segment import resample

COLLECT_DIR = OWN_DIR / "collected"
OUT_DIR = LANDMARK_DIR / "own"


def check_raw(raw: np.ndarray, label: str, min_frames: int, min_hands: float) -> str | None:
    """Return a reason to skip this raw (T, 227) clip, or None if it is usable."""
    if raw.ndim != 2 or raw.shape[1] != N_FEATURES:
        return f"shape {tuple(raw.shape)} is not (T, {N_FEATURES})"
    if raw.shape[0] < min_frames:
        return f"only {raw.shape[0]} frames"
    if not np.all(np.isfinite(raw)):
        return "contains NaN or infinite values"
    if label != IDLE_LABEL:
        hands = float(np.mean(np.any(raw[:, -2:] > 0.5, axis=1)))
        if hands < min_hands:
            return f"hands visible in only {hands:.0%} of frames"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--min-hands", type=float, default=0.3,
                    help="share of frames that must show a hand for a sign clip (idle is exempt)")
    args = ap.parse_args()

    metas = sorted(COLLECT_DIR.glob("*.json"))
    if not metas:
        raise SystemExit(f"No recorded clips found in {COLLECT_DIR}")
    valid_labels = set(SIGNS) | {IDLE_LABEL}

    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []
    for meta_path in metas:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            skipped.append((meta_path.stem, "unreadable .json"))
            continue
        clip_id = meta.get("clip_id") or meta_path.stem
        label, signer = meta.get("label", ""), str(meta.get("signer_id", "")).strip()
        npy = COLLECT_DIR / f"{clip_id}.npy"  # do not trust the stored path: it may be from another machine

        if not npy.exists():
            skipped.append((clip_id, "raw .npy file is missing"))
            continue
        if not signer:
            skipped.append((clip_id, "no signer id"))
            continue
        if label not in valid_labels:
            skipped.append((clip_id, f"label '{label}' is not in SIGNS (add it to config.py or ignore)"))
            continue

        raw = np.load(npy)
        why = check_raw(raw, label, args.min_frames, args.min_hands)
        if why:
            skipped.append((clip_id, why))
            continue

        if not args.dry_run:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            clip = resample(normalise_clip(raw.astype(np.float32)), SEQ_LEN)
            assert clip.shape == (SEQ_LEN, N_FEATURES), clip.shape
            np.save(OUT_DIR / f"{clip_id}.npy", clip.astype(np.float32))

        rows.append(
            {
                "clip_id": clip_id,
                "label": label,
                "signer_id": signer,
                "source": "own",
                "split_hint": "own-web",
                "path": f"own/{clip_id}.npy",  # relative to data/landmarks, so the project can move
                "n_frames_original": int(raw.shape[0]),
                "video_id": "",
            }
        )

    # ---- report -----------------------------------------------------------
    print(f"found {len(metas)} recorded clips: {len(rows)} usable, {len(skipped)} skipped")
    for clip_id, why in skipped[:15]:
        print(f"  skipped {clip_id}: {why}")
    if len(skipped) > 15:
        print(f"  ... and {len(skipped) - 15} more")

    by_label: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_label[r["label"]][r["signer_id"]] += 1
    signers = sorted({r["signer_id"] for r in rows})
    print(f"\nrecorded people: {', '.join(signers) or '-'}")
    print(f"{'label':<14}" + "".join(f"{s:>8}" for s in signers) + f"{'total':>8}")
    for label in sorted(by_label):
        counts = by_label[label]
        print(f"{label:<14}" + "".join(f"{counts.get(s, 0):>8}" for s in signers) + f"{sum(counts.values()):>8}")
    missing = [s for s in SIGNS if s not in by_label]
    if missing:
        print(f"\nno recordings yet for: {', '.join(missing)}")
    if IDLE_LABEL not in by_label:
        print("\nWARNING: no idle clips. Without them the model can never answer 'nothing'.")
    if len(signers) < 3:
        print(f"\nNOTE: only {len(signers)} recorded person(s). The model can learn their hands "
              "instead of the signs; test on someone who is not in the training data.")

    if args.dry_run:
        print("\n(dry run: nothing written)")
        return 0

    # ---- merge into metadata.csv -------------------------------------------
    existing: list[dict] = []
    if METADATA_CSV.exists():
        shutil.copy(METADATA_CSV, METADATA_CSV.with_name("metadata.csv.bak"))
        with METADATA_CSV.open(newline="", encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))
    else:
        print("\nNOTE: metadata.csv did not exist, so it will contain only your own clips. "
              "Run scripts/extract_wlasl_landmarks.py first if you also want the WLASL clips.")

    new_ids = {r["clip_id"] for r in rows}
    kept = [r for r in existing if r["clip_id"] not in new_ids]
    write_metadata(kept + rows)

    n_wlasl = sum(1 for r in kept if r.get("source") == "wlasl")
    n_own = sum(1 for r in kept + rows if r.get("source") == "own")
    print(f"\nmetadata.csv now has {len(kept) + len(rows)} clips: {n_wlasl} WLASL + {n_own} own")
    print("Next: python scripts/train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
