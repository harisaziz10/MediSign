"""Step 2.1: train the final model and save everything the app needs.

    python scripts/train.py --model cnn1d
    python scripts/train.py --model bilstm --epochs 200

Trains on all clips except one held-out signer-grouped fold (used for early
stopping), then writes:
    data/models/<model>.pt        checkpoint + label map + config
    data/models/label_map.json    class order (travels with the model)
    data/models/references.json   medoid animation per sign for the web app

Headline numbers come from scripts/evaluate.py, not from here.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import torch

import _path  # noqa: F401

from medisign.config import MODEL_DIR, REPORT_DIR, TRAIN, all_labels
from medisign.dataset import class_counts, grouped_folds, load_dataset
from medisign.reference import build_references
from medisign.train import config_to_dict, save_label_map, set_seed, train_one


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="cnn1d", choices=["cnn1d", "bilstm", "gru"])
    ap.add_argument("--epochs", type=int, default=TRAIN.epochs)
    ap.add_argument("--seed", type=int, default=TRAIN.seed)
    ap.add_argument("--hidden", type=int, default=TRAIN.hidden)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument(
        "--own-in-train",
        action="store_true",
        help="always train on clips you recorded yourself; validate only on WLASL signers",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = TRAIN
    cfg.epochs, cfg.seed, cfg.hidden = args.epochs, args.seed, args.hidden
    cfg.augment = not args.no_augment
    set_seed(cfg.seed)

    X, y, groups, labels = load_dataset(labels=all_labels())
    print(f"{len(X)} clips, {len(labels)} classes, {len(set(map(str, groups)))} signers")
    counts = class_counts(y, labels)
    thin = [k for k, v in counts.items() if v < 5]
    if thin:
        print(f"WARNING: very few examples for: {', '.join(thin)}")

    own_mask = np.array([not str(g).startswith("wlasl_") for g in groups])
    wlasl_idx = np.where(~own_mask)[0]

    if args.own_in_train and len(wlasl_idx) > 0:
        # Hold out WLASL signers only, so every clip you recorded is trained on.
        folds = grouped_folds(groups[wlasl_idx], n_folds=cfg.n_folds, seed=cfg.seed)
        val_idx = wlasl_idx[folds[0]]
        print("--own-in-train: validation uses WLASL signers only, so this number says "
              "nothing about how well it reads YOU. Test with a different person.")
    else:
        folds = grouped_folds(groups, n_folds=cfg.n_folds, seed=cfg.seed)
        val_idx = folds[0]
        own_in_val = int(own_mask[val_idx].sum())
        if own_in_val:
            print(f"WARNING: {own_in_val} of your own clips landed in the validation fold, "
                  "so the model is NOT trained on them. Re-run with --own-in-train.")
    val_set = set(val_idx.tolist())
    train_idx = np.array([i for i in range(len(y)) if i not in val_set])
    print(f"train {len(train_idx)} clips ({int(own_mask[train_idx].sum())} of them your own) / "
          f"val {len(val_idx)} clips (validation signers held out)")

    model, hist = train_one(
        args.model,
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        n_classes=len(labels),
        cfg=cfg,
        device=args.device,
    )

    ckpt = MODEL_DIR / f"{args.model}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels,
            "model_name": args.model,
            "hidden": cfg.hidden,
            "dropout": cfg.dropout,
            "config": config_to_dict(cfg),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "val_acc": hist.best_val_acc,
        },
        ckpt,
    )
    save_label_map(labels, extra={"model": args.model, "val_acc": hist.best_val_acc})
    build_references(X, y, labels)

    (REPORT_DIR / f"train_history_{args.model}.json").write_text(
        json.dumps(
            {
                "train_loss": hist.train_loss,
                "val_loss": hist.val_loss,
                "val_acc": hist.val_acc,
                "best_epoch": hist.best_epoch,
                "class_counts": counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nbest held-out-signer validation accuracy: {hist.best_val_acc:.3f}")
    print(f"saved {ckpt}")
    print("This is a validation number, not the reported result. Run:")
    print("    python scripts/evaluate.py")
    print("    python scripts/export_onnx.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
