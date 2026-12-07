"""Step 1.2a: check our hospital vocabulary against the real WLASL file.

Do not trust the candidate list in config.py. This script reads
`data/raw/WLASL_v0.3.json` and prints, per word: how many video entries exist,
how many *distinct signers* there are, and whether that clears the minimums in
config.py. It also suggests replacements from the best-covered glosses.

    python scripts/check_vocab.py
    python scripts/check_vocab.py --suggest 30
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import _path  # noqa: F401

from medisign.config import (
    MIN_SIGNERS_PER_SIGN,
    MIN_VIDEOS_PER_SIGN,
    REPORT_DIR,
    SIGNS,
    WLASL_JSON,
)


def load_wlasl(path=WLASL_JSON) -> list[dict]:
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            "Download WLASL_v0.3.json from the official WLASL repository "
            "(academic / computational use only) and put it there."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def summarise(entries: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for entry in entries:
        gloss = str(entry.get("gloss", "")).strip().lower()
        instances = entry.get("instances", [])
        signers = {str(i.get("signer_id")) for i in instances}
        splits = Counter(str(i.get("split", "?")) for i in instances)
        out[gloss] = {
            "videos": len(instances),
            "signers": len(signers),
            "splits": dict(splits),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suggest", type=int, default=25, help="how many well-covered glosses to list")
    args = ap.parse_args()

    stats = summarise(load_wlasl())
    print(f"WLASL contains {len(stats)} glosses.\n")

    header = f"{'sign':<14}{'videos':>7}{'signers':>9}  status"
    print(header)
    print("-" * len(header))

    ok, weak, missing = [], [], []
    for sign in SIGNS:
        key = sign.strip().lower()
        s = stats.get(key)
        if s is None:
            missing.append(sign)
            print(f"{sign:<14}{'-':>7}{'-':>9}  NOT IN WLASL - must be replaced")
            continue
        flag = "ok"
        if s["videos"] < MIN_VIDEOS_PER_SIGN or s["signers"] < MIN_SIGNERS_PER_SIGN:
            flag = f"THIN (min {MIN_VIDEOS_PER_SIGN} videos / {MIN_SIGNERS_PER_SIGN} signers)"
            weak.append(sign)
        else:
            ok.append(sign)
        print(f"{sign:<14}{s['videos']:>7}{s['signers']:>9}  {flag}")

    print(f"\nok: {len(ok)}   thin: {len(weak)}   missing: {len(missing)}")
    if missing:
        print(f"missing: {', '.join(missing)}")
    if weak:
        print(f"thin:    {', '.join(weak)}")

    if args.suggest:
        print(f"\nBest-covered glosses in WLASL (top {args.suggest}), as replacement candidates:")
        ranked = sorted(stats.items(), key=lambda kv: (-kv[1]["signers"], -kv[1]["videos"]))
        for gloss, s in ranked[: args.suggest]:
            print(f"  {gloss:<18} videos={s['videos']:<4} signers={s['signers']}")

    report = REPORT_DIR / "vocab_check.json"
    report.write_text(
        json.dumps(
            {
                "candidates": {s: stats.get(s.lower()) for s in SIGNS},
                "ok": ok,
                "thin": weak,
                "missing": missing,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWritten: {report}")
    r
    print("Decide the final sign list, then edit SIGNS in src/medisign/config.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
