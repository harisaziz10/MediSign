"""Step 1.2b: download only the WLASL videos for our chosen signs.

Many WLASL URLs are dead - that is normal and expected. This script skips
failures, keeps going, and writes a report of exactly what was downloaded and
what was lost, so the data situation stays honest.

    python scripts/download_wlasl.py --dry-run
    python scripts/download_wlasl.py
    python scripts/download_wlasl.py --signs hello water doctor

WLASL is for academic / computational use only. Do not redistribute the videos.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import _path  # noqa: F401

from medisign.config import (
    DOWNLOAD_TIMEOUT_S,
    DOWNLOAD_WORKERS,
    MIN_SIGNERS_PER_SIGN,
    MIN_VIDEOS_PER_SIGN,
    REPORT_DIR,
    SIGNS,
    VIDEO_DIR,
    WLASL_JSON,
)

UA = "Mozilla/5.0 (compatible; MediSign-university-project/0.1)"


def collect_targets(signs: list[str]) -> list[dict]:
    if not WLASL_JSON.exists():
        raise SystemExit(f"{WLASL_JSON} not found - see scripts/check_vocab.py")
    wanted = {s.strip().lower() for s in signs}
    targets = []
    for entry in json.loads(WLASL_JSON.read_text(encoding="utf-8")):
        gloss = str(entry.get("gloss", "")).strip().lower()
        if gloss not in wanted:
            continue
        for inst in entry.get("instances", []):
            targets.append(
                {
                    "gloss": gloss,
                    "video_id": str(inst.get("video_id")),
                    "signer_id": str(inst.get("signer_id")),
                    "split": str(inst.get("split", "")),
                    "url": inst.get("url", ""),
                    "bbox": inst.get("bbox"),
                    "frame_start": int(inst.get("frame_start", 1)),
                    "frame_end": int(inst.get("frame_end", -1)),
                    "variation_id": inst.get("variation_id"),
                    "fps": inst.get("fps"),
                }
            )
    return targets


def fetch(target: dict) -> dict:
    gloss = target["gloss"]
    out_dir = VIDEO_DIR / gloss.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{target['video_id']}.mp4"

    if dest.exists() and dest.stat().st_size > 1024:
        return {**target, "status": "cached", "path": str(dest)}

    url = target["url"]
    if not url:
        return {**target, "status": "no-url", "path": ""}
    if "youtube.com" in url or "youtu.be" in url:
        # Not downloaded here: YouTube needs a separate tool and its own terms.
        return {**target, "status": "skipped-youtube", "path": ""}

    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as resp:
            data = resp.read()
        if len(data) < 2048:
            return {**target, "status": "too-small", "path": ""}
        dest.write_bytes(data)
        return {**target, "status": "ok", "path": str(dest)}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return {**target, "status": f"failed:{exc.__class__.__name__}", "path": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--signs", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=DOWNLOAD_WORKERS)
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after N videos")
    args = ap.parse_args()

    signs = args.signs or SIGNS
    targets = collect_targets(signs)
    if args.limit:
        targets = targets[: args.limit]

    print(f"{len(targets)} video entries across {len(signs)} signs")
    if args.dry_run:
        per_sign: dict[str, set] = {}
        for t in targets:
            per_sign.setdefault(t["gloss"], set()).add(t["signer_id"])
        for sign in signs:
            key = sign.lower()
            n = sum(1 for t in targets if t["gloss"] == key)
            print(f"  {sign:<14} entries={n:<4} signers={len(per_sign.get(key, ()))}")
        return 0

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, t): t for t in targets}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            if i % 20 == 0 or i == len(targets):
                got = sum(1 for x in results if x["status"] in ("ok", "cached"))
                print(f"  {i}/{len(targets)}  kept {got}")

    report_path = REPORT_DIR / "download_report.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nPer-sign result (only successfully downloaded videos count):")
    print(f"{'sign':<14}{'videos':>7}{'signers':>9}  note")
    print("-" * 46)
    warn = []
    for sign in signs:
        key = sign.lower()
        got = [r for r in results if r["gloss"] == key and r["status"] in ("ok", "cached")]
        signers = {r["signer_id"] for r in got}
        note = ""
        if len(got) < MIN_VIDEOS_PER_SIGN or len(signers) < MIN_SIGNERS_PER_SIGN:
            note = "TOO THIN - consider swapping this word"
            warn.append(sign)
        print(f"{sign:<14}{len(got):>7}{len(signers):>9}  {note}")

    lost = [r for r in results if r["status"] not in ("ok", "cached")]
    print(f"\nlost {len(lost)} of {len(results)} entries. Reasons:")
    reasons: dict[str, int] = {}
    for r in lost:
        reasons[r["status"]] = reasons.get(r["status"], 0) + 1
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<28} {v}")

    if warn:
        print(f"\nACTION: these signs are too thin to train honestly: {', '.join(warn)}")
        print("Swap them for better-covered glosses (scripts/check_vocab.py --suggest).")
    print(f"\nReport: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
