"""Step 2.1/4.2: the three numbers, honestly.

Rule 4 of the design: never report a random split on its own. This script
produces, on identical data:

  1. random split        - leaky, shown only to expose how much it flatters us
  2. signer-grouped CV   - the real WLASL number
  3. own-webcam test     - clips from people never used in training or tuning

plus per-class precision/recall/F1, confusion matrices, and the idle
false-positive rate.

    python scripts/evaluate.py                  # all sequence models
    python scripts/evaluate.py --models cnn1d --baselines
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import _path  # noqa: F401

from medisign.baselines import build_baselines, flatten_static
from medisign.config import REPORT_DIR, TRAIN, all_labels
from medisign.dataset import grouped_folds, load_dataset, random_split, read_metadata
from medisign.train import predict_proba, set_seed, train_one


def metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix

    rep = classification_report(
        y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    return {"report": rep, "confusion": cm.tolist(), "accuracy": float((y_true == y_pred).mean())}


def save_confusion(cm: list[list[int]], labels: list[str], name: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    cm_arr = np.asarray(cm, dtype=float)
    norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.45 * len(labels) + 3, 0.45 * len(labels) + 3))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(name)
    fig.tight_layout()
    out = REPORT_DIR / f"confusion_{name}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  confusion matrix -> {out}")


def idle_false_positive_rate(probs: np.ndarray, y_true: np.ndarray, idle_index: int,
                             threshold: float = 0.8) -> float:
    """Fraction of true-idle clips that confidently fire a *sign*."""
    mask = y_true == idle_index
    if not mask.any():
        return float("nan")
    p = probs[mask]
    top = p.argmax(axis=1)
    conf = p.max(axis=1)
    return float(((top != idle_index) & (conf >= threshold)).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=["cnn1d", "bilstm", "gru"])
    ap.add_argument("--baselines", action="store_true", help="also run the static Level 1 models")
    ap.add_argument("--folds", type=int, default=TRAIN.n_folds)
    ap.add_argument("--epochs", type=int, default=TRAIN.epochs)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = TRAIN
    cfg.epochs = args.epochs
    set_seed(cfg.seed)
    labels = all_labels()
    idle_index = labels.index("idle")

    clips = read_metadata()
    wlasl = [c for c in clips if c.source == "wlasl"]
    own = [c for c in clips if c.source == "own"]
    print(f"{len(wlasl)} WLASL clips, {len(own)} own clips")

    X, y, groups, _ = load_dataset(wlasl, labels)
    results: dict[str, dict] = {}

    # ---------- 1. random split (leaky) ----------------------------------
    print("\n[1/3] random split (LEAKY - for comparison only)")
    tr, te = random_split(len(y), seed=cfg.seed)
    for name in args.models:
        model, _ = train_one(name, X[tr], y[tr], X[te], y[te], len(labels), cfg,
                             args.device, verbose=False)
        probs = predict_proba(model, X[te], args.device)
        m = metrics(y[te], probs.argmax(1), labels)
        results.setdefault(name, {})["random_split"] = m["accuracy"]
        print(f"  {name:<8} accuracy {m['accuracy']:.3f}")

    # ---------- 2. signer-grouped CV (the real number) --------------------
    print(f"\n[2/3] signer-grouped {args.folds}-fold CV (REPORT THIS)")
    folds = grouped_folds(groups, args.folds, cfg.seed)
    for name in args.models:
        accs, all_true, all_pred, all_probs = [], [], [], []
        for k, test_idx in enumerate(folds):
            if len(test_idx) == 0:
                continue
            train_idx = np.array([i for i in range(len(y)) if i not in set(test_idx.tolist())])
            model, _ = train_one(name, X[train_idx], y[train_idx], X[test_idx], y[test_idx],
                                 len(labels), cfg, args.device, verbose=False)
            probs = predict_proba(model, X[test_idx], args.device)
            pred = probs.argmax(1)
            accs.append(float((pred == y[test_idx]).mean()))
            all_true.append(y[test_idx])
            all_pred.append(pred)
            all_probs.append(probs)
            print(f"  {name:<8} fold {k}: {accs[-1]:.3f}")
        yt, yp = np.concatenate(all_true), np.concatenate(all_pred)
        m = metrics(yt, yp, labels)
        results[name]["grouped_cv_mean"] = float(np.mean(accs))
        results[name]["grouped_cv_std"] = float(np.std(accs))
        results[name]["grouped_cv_report"] = m["report"]
        results[name]["idle_fpr"] = idle_false_positive_rate(
            np.concatenate(all_probs), yt, idle_index
        )
        save_confusion(m["confusion"], labels, f"grouped_{name}")
        print(f"  {name:<8} MEAN {np.mean(accs):.3f} +/- {np.std(accs):.3f}")

    # ---------- 3. own-webcam test (unseen signers) -----------------------
    print("\n[3/3] own-webcam test (people never used in training)")
    if not own:
        print("  SKIPPED: no own recordings yet. Run scripts/record_own_data.py.")
        for name in args.models:
            results[name]["own_webcam"] = None
    else:
        Xo, yo, _, _ = load_dataset(own, labels)
        for name in args.models:
            model, _ = train_one(name, X, y, Xo, yo, len(labels), cfg, args.device, verbose=False)
            probs = predict_proba(model, Xo, args.device)
            m = metrics(yo, probs.argmax(1), labels)
            results[name]["own_webcam"] = m["accuracy"]
            save_confusion(m["confusion"], labels, f"own_{name}")
            print(f"  {name:<8} accuracy {m['accuracy']:.3f}  ({len(yo)} clips)")

    # ---------- Level 1 static baselines ---------------------------------
    if args.baselines:
        print("\n[extra] static single-frame baselines, signer-grouped")
        Xs = flatten_static(X)
        for bname, clf in build_baselines(cfg.seed).items():
            accs = []
            for test_idx in folds:
                if len(test_idx) == 0:
                    continue
                train_idx = np.array([i for i in range(len(y)) if i not in set(test_idx.tolist())])
                clf.fit(Xs[train_idx], y[train_idx])
                accs.append(float((clf.predict(Xs[test_idx]) == y[test_idx]).mean()))
            results[bname] = {"grouped_cv_mean": float(np.mean(accs))}
            print(f"  {bname:<14} {np.mean(accs):.3f}")

    # ---------- table -----------------------------------------------------
    print("\n" + "=" * 72)
    print(f"{'model':<14}{'random(leaky)':>15}{'grouped CV':>14}{'own webcam':>13}{'idle FP':>10}")
    print("-" * 72)
    for name, r in results.items():
        rnd = f"{r.get('random_split', float('nan')):.3f}" if r.get("random_split") is not None else "-"
        grp = f"{r.get('grouped_cv_mean', float('nan')):.3f}"
        own_a = r.get("own_webcam")
        ownt = f"{own_a:.3f}" if own_a is not None else "-"
        fpr = r.get("idle_fpr")
        fprt = f"{fpr:.3f}" if fpr is not None and fpr == fpr else "-"
        print(f"{name:<14}{rnd:>15}{grp:>14}{ownt:>13}{fprt:>10}")
    print("=" * 72)
    print("The gap between column 1 and column 2 is the leakage. Report column 2 and 3.")

    out = REPORT_DIR / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
