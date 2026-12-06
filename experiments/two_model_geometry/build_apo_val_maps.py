"""Recreate the shared APO probability maps for the 418 FASC validation images.

Several validation analyses (``val_proxy.py``, ``val_segment_gap.py``,
``val_fl_rules.py``) hold the APO map fixed across FASC models.  The original
maps were cached outside the public export; this script regenerates them with
one APO checkpoint, at the model's own input size, then resizes each map to the
512x512 canonical grid used by the analyses.

    python experiments/two_model_geometry/build_apo_val_maps.py \
        --ckpt checkpoints/apo_b4_fullw_e40_best.pt \
        --out analysis/fasc_optimization/remote_apo_val
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from umud.infer import load_checkpoint, pick_device, predict
from umud.paths import ROOT, SPLIT_MANIFEST


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(ROOT / "analysis/fasc_optimization/remote_apo_val"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    model, size, ck = load_checkpoint(args.ckpt, device)
    print(f"device={device} encoder={ck.get('encoder')} size={size}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with SPLIT_MANIFEST.open(newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["task"] == "fasc" and r["split"] == "validation" and r["kept"] == "1"]
    print(f"{len(rows)} validation images")
    for i, r in enumerate(rows, 1):
        path = ROOT / r["image_path"]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        prob = predict(model, size, gray, device)
        prob = cv2.resize(prob.astype(np.float32), (512, 512), interpolation=cv2.INTER_LINEAR)
        np.save(out / (Path(r["image_id"]).stem + ".npy"), prob)
        if i % 50 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
