"""Size-limited hole filling for Apo predictions (single model post-processing).

Only background regions fully enclosed by the prediction and smaller than a
threshold are filled, so the large inter-band background is untouched.  The
threshold is meant to be chosen on TRAIN and then applied to validation.

    python apo_holefill.py --ckpt .../apo_best.pt --split validation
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
AREAS = [0, 20, 50, 100, 200, 500, 1000]


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def fill_small(q, area):
    """q: uint8 512x512 prediction.  Fill enclosed background blobs < area."""
    if area <= 0:
        return q
    inv = (q == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = q.copy()
    h, w = q.shape
    for c in range(1, n):
        x, y, ww, hh, a = st[c]
        if a < area and x > 0 and y > 0 and x + ww < w and y + hh < h:
            out[lab == c] = 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prep", default="artifacts/prep/clean_split_box")
    ap.add_argument("--split", default="validation", choices=["train", "validation"])
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == args.split and r["kept"] == "1"]
    d = np.load(ROOT / args.prep / "apo.npz")
    X, split, names = d["X"], d["split"], d["names"]
    by_name = {r["image_id"]: r for r in rows}
    idx = [j for j in np.nonzero(split == args.split)[0][::args.stride] if str(names[j]) in by_name]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    out = {a: [] for a in AREAS}
    with torch.no_grad():
        for j in idx:
            r = by_name[str(names[j])]
            x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            q = (cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
            g = mask512(ROOT / r["mask_path"])
            for a in AREAS:
                out[a].append(dice(fill_small(q, a), g))
    for a in AREAS:
        print(f"{args.split} area<{a:>4}: {np.mean(out[a]):.5f}")


if __name__ == "__main__":
    main()
