#!/usr/bin/env python3
"""
Evaluate an AstroHybrid checkpoint on a frozen split and probe flux-scale robustness.

Reports accuracy, macro/weighted F1, log loss, per-class report and confusion matrix on the
held-out split, plus a "flux-scale stress test": every cutout is multiplied by a constant
(0.1x, 10x, ...) and we measure how many predictions change. Morphology (COMPACT / EXTENDED /
FRII) should not depend on absolute brightness, so a robust model keeps most predictions.

Usage:
python evaluate.py --model GaussianOn_MinimumLoss_400epochs.pt --npy_dir path/to/NPY_FILES
python evaluate.py --model path/to/checkpoint.pt --npy_dir path/to/NPY_FILES --normalize asinh --json_out results/custom_test.json
"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from streamlined_model import LABELS, load_trained_model, normalize_cutout

DEFAULT_SCALES = (0.1, 10.0)


def predict_arrays(model, X, G, normalize_mode="none", device="cpu", batch_size=256):
    """Return softmax probabilities (N, n_classes) for raw-flux cutouts X (N,H,W) and features G (N,3)."""
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = np.stack([normalize_cutout(x, mode=normalize_mode) for x in X[i:i + batch_size]])
            xt = torch.tensor(xb, dtype=torch.float32).unsqueeze(1).to(device)
            gt = torch.tensor(G[i:i + batch_size], dtype=torch.float32).to(device)
            probs.append(torch.softmax(model(xt, gt), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def summarize(y_true, probs):
    y_pred = probs.argmax(axis=1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "log_loss": float(log_loss(y_true, probs, labels=list(range(len(LABELS))))),
        "support": {LABELS[i]: int(c) for i, c in enumerate(np.bincount(y_true, minlength=len(LABELS)))},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist(),
    }


def flux_scale_stress(model, X, G, y, scales=DEFAULT_SCALES, normalize_mode="none"):
    """
    Multiply each cutout by a constant and report how often the prediction changes.
    The Gaussian features are scale-invariant (the fitter normalizes by the peak), so G is reused.
    FAINT is excluded from the flip rate because "faint" is partly defined by brightness.
    """
    base = predict_arrays(model, X, G, normalize_mode).argmax(axis=1)
    morph = y != LABELS.index("FAINT")
    out = {}
    for s in scales:
        pred = predict_arrays(model, X * np.float32(s), G, normalize_mode).argmax(axis=1)
        out[str(s)] = {
            "accuracy": float(accuracy_score(y, pred)),
            "changed_all": float(np.mean(pred != base)),
            "changed_non_faint": float(np.mean(pred[morph] != base[morph])),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate AstroHybrid on a frozen split.")
    ap.add_argument("--model", required=True, help="Path to .pt state_dict")
    ap.add_argument("--npy_dir", required=True, help="Directory with X_{split}.npy, G_{split}.npy, y_{split}.npy")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--normalize", default="none", choices=["none", "minmax", "zscore", "asinh"],
                    help="Must match the normalization the checkpoint was trained with")
    ap.add_argument("--scales", type=float, nargs="*", default=list(DEFAULT_SCALES))
    ap.add_argument("--json_out", default=None, help="Optional path to write metrics as JSON")
    args = ap.parse_args()

    X = np.load(os.path.join(args.npy_dir, f"X_{args.split}.npy")).astype(np.float32)
    G = np.load(os.path.join(args.npy_dir, f"G_{args.split}.npy")).astype(np.float32)
    y = np.load(os.path.join(args.npy_dir, f"y_{args.split}.npy")).astype(np.int64)

    model = load_trained_model(args.model)
    probs = predict_arrays(model, X, G, args.normalize)
    result = {"model": os.path.basename(args.model), "split": args.split, "normalize": args.normalize}
    result.update(summarize(y, probs))
    result["flux_scale_stress"] = flux_scale_stress(model, X, G, y, args.scales, args.normalize)

    print(f"\n{result['model']} on {args.split} (n={result['n']}, normalize={args.normalize})")
    print(f"  accuracy {result['accuracy']:.3f} | F1 macro {result['f1_macro']:.3f} | "
          f"F1 weighted {result['f1_weighted']:.3f} | log loss {result['log_loss']:.3f}")
    print(classification_report(y, probs.argmax(axis=1), target_names=LABELS, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):", LABELS)
    print(np.array(result["confusion_matrix"]))
    print("\nFlux-scale stress test (cutout x scale):")
    for s, r in result["flux_scale_stress"].items():
        print(f"  x{s:<6} accuracy {r['accuracy']:.3f} | predictions changed: all {r['changed_all']:.1%}, "
              f"non-FAINT {r['changed_non_faint']:.1%}")

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
