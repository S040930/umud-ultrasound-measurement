"""Multi-scale inference of ONE model: average the 512x768 and 640x960 probabilities.

This is test-time augmentation of a single checkpoint, not a model ensemble.
Reports canonical 512x512 Dice for each scale alone and for the average.

    python multi_scale.py --ckpt .../apo_best.pt --preps clean_split_box,clean_split_960
"""
import argparse
import csv

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--preps", default="artifacts/prep/clean_split_box,clean_split_960")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == "validation" and r["kept"] == "1"]
    preps = args.preps.split(",")
    ds = []
    for p in preps:
        d = np.load(ROOT / p / "apo.npz")
        va = np.nonzero(d["split"] == "validation")[0]
        assert [str(d["names"][j]) for j in va] == [r["image_id"] for r in rows]
        ds.append((d["X"], va))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    m = smp.Unet(ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    print("epoch", ck.get("epoch"), "ckpt val", ck.get("val_dice"))

    per = [[] for _ in preps]
    avg = []
    for k, r in enumerate(rows):
        probs = []
        for (X, va), _ in zip(ds, preps):
            x = torch.from_numpy(X[va[k]].astype(np.float32) / 255)[None, None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            probs.append(cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR))
        g = mask512(ROOT / r["mask_path"])
        for i, p in enumerate(probs):
            per[i].append(dice(p > 0.5, g))
        avg.append(dice(np.mean(probs, 0) > 0.5, g))
    for p, v in zip(preps, per):
        print(f"{p:16s} {np.mean(v):.4f}")
    print(f"{'average':16s} {np.mean(avg):.4f}")


if __name__ == "__main__":
    main()
