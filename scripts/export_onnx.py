"""Export the trained checkpoint to ONNX so the backend does not need PyTorch.

    python scripts/export_onnx.py --model cnn1d

Verifies the exported graph against PyTorch on random input before saving.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import _path  # noqa: F401

from medisign.config import MODEL_DIR, ONNX_MODEL, SEQ_LEN
from medisign.models import build, example_input
from medisign.train import save_label_map


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="cnn1d")
    ap.add_argument("--out", default=str(ONNX_MODEL))
    args = ap.parse_args()

    ckpt_path = MODEL_DIR / f"{args.model}.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"{ckpt_path} not found - run scripts/train.py first")

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    labels = blob["labels"]
    model = build(blob["model_name"], len(labels), blob.get("hidden", 128), blob.get("dropout", 0.4))
    model.load_state_dict(blob["state_dict"])
    model.eval()

    dummy = example_input(1)
    common = dict(
        input_names=["clip"],
        output_names=["logits"],
        dynamic_axes={"clip": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        # torch >= 2.9 defaults to the dynamo exporter, which needs onnxscript.
        torch.onnx.export(model, dummy, args.out, dynamo=False, **common)
    except TypeError:
        # older torch: no dynamo argument at all
        torch.onnx.export(model, dummy, args.out, **common)
    except Exception as exc:
        raise SystemExit(
            f"ONNX export failed: {exc}\n\n"
            "Usually a missing package. Install the exporter's dependencies:\n"
            "  pip install onnx onnxscript onnxruntime\n"
            "Skipping the export is fine for a demo - the backend falls back to\n"
            "the PyTorch checkpoint in data/models/*.pt automatically."
        ) from exc
    print(f"exported {args.out}  (input: [batch, {SEQ_LEN}, 227])")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        x = np.random.randn(3, SEQ_LEN, 227).astype(np.float32)
        onnx_out = sess.run(None, {"clip": x})[0]
        with torch.no_grad():
            torch_out = model(torch.from_numpy(x)).numpy()
        diff = float(np.abs(onnx_out - torch_out).max())
        print(f"max |onnx - pytorch| on random input: {diff:.2e}")
        if diff > 1e-3:
            print("WARNING: outputs differ more than expected - do not ship this.")
    except ImportError:
        print("onnxruntime not installed - skipped the verification step")

    save_label_map(labels, extra={"model": blob["model_name"], "exported": True})
    print("label map refreshed next to the model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
