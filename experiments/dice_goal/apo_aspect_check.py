"""Feed each image at its native aspect ratio (height 512) and resize p to 512x512.

The training grid is 512x768 (aspect 1.5); this checks whether preserving the
mask's native aspect at inference improves the canonical Dice.

    python apo_aspect_check.py --ckpt .../apo_best.pt --split validation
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
    return a > (0 if mode == cv2.INTER_AREA else 127), im.shape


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
    base, asp = [], []
    with torch.no_grad():
        for j in idx:
            r = by_name[str(names[j])]
            g, mshape = mask512(ROOT / r["mask_path"])
            img = X[j]
            h, w = img.shape
            x = torch.from_numpy(img.astype(np.float32) / 255)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            base.append(dice(cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5, g))
            # native aspect: height 512, width proportional to the mask canvas
            mh, mw = int(mshape[0]), int(mshape[1])
            tw = int(round(512 * mw / mh / 16)) * 16
            im2 = cv2.resize(img, (tw, 512), interpolation=cv2.INTER_AREA)
            x2 = torch.from_numpy(im2.astype(np.float32) / 255)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p2 = torch.sigmoid(m(x2)).float().cpu().numpy()[0, 0]
            asp.append(dice(cv2.resize(p2, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5, g))
    a, b = np.array(base), np.array(asp)
    print(f"{args.split} n={len(a)} base {a.mean():.5f} aspect {b.mean():.5f} diff {(b-a).mean():+.5f} "
          f"wins {(b>a).sum()}/{(b<a).sum()}")


if __name__ == "__main__":
    main()
