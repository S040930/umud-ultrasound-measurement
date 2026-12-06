"""Compare probability-resize interpolations for the canonical 512x512 Dice.

The GT is built by area-averaging the native mask (INTER_AREA > 0), so
area-averaging the predicted probability may match it better than bilinear.

    python apo_resize_check.py --ckpt .../apo_b4_cont20/apo_best.pt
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


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prep", default="artifacts/prep/clean_split_box")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == "validation" and r["kept"] == "1"]
    d = np.load(ROOT / args.prep / "apo.npz")
    X, split = d["X"], d["split"]
    va = np.nonzero(split == "validation")[0]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    out = {"linear": [], "area": [], "nearest": []}
    with torch.no_grad():
        for j, r in zip(va, rows):
            x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            g = mask512(ROOT / r["mask_path"])
            for k, mode in (("linear", cv2.INTER_LINEAR), ("area", cv2.INTER_AREA),
                            ("nearest", cv2.INTER_NEAREST)):
                q = cv2.resize(p, (512, 512), interpolation=mode) > 0.5
                out[k].append(dice(q, g))
    for k, v in out.items():
        print(k, len(v), f"{np.mean(v):.5f}")
    a, b = np.array(out["linear"]), np.array(out["area"])
    print(f"area - linear: {np.mean(b - a):+.5f}  wins {(b > a).sum()}/{(b < a).sum()}/{(a == b).sum()}")


if __name__ == "__main__":
    main()
