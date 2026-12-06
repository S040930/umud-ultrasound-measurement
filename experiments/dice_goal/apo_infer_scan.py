"""Compare APO inference variants on the clean validation fold."""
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


def keep_largest(q, k):
    n, lab, st, _ = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=8)
    if n <= 1:
        return q
    order = np.argsort(st[1:, cv2.CC_STAT_AREA])[::-1][:k] + 1
    out = np.zeros(q.shape, np.uint8)
    for c in order:
        out[lab == c] = 1
    return out > 0


def fill_holes(q):
    qq = q.astype(np.uint8)
    h, w = qq.shape
    ff = qq.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    holes = ff == 0
    return q | holes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == "validation" and r["kept"] == "1"]
    dn = np.load(ROOT / "artifacts/prep/clean_split_box/apo.npz")
    dc = np.load(ROOT / "artifacts/prep/clean_split_512/apo.npz")
    XN, XC = dn["X"], dc["X"]
    va = np.nonzero(dn["split"] == "validation")[0]
    assert [str(dn["names"][j]) for j in va] == [r["image_id"] for r in rows]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    m = smp.Unet(ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    print("epoch", ck["epoch"], "val_dice", ck["val_dice"])

    variants = {k: [] for k in ("native", "canon", "canon_k2", "canon_k2_fill", "native_k2_fill")}
    thr = {t: [] for t in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)}
    for j, r in zip(va, rows):
        g = mask512(ROOT / r["mask_path"])
        for tag, X in (("native", XN), ("canon", XC)):
            x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            if tag == "native":
                pn = cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR)
                qn = pn > 0.5
                variants["native"].append(dice(qn, g))
                variants["native_k2_fill"].append(dice(fill_holes(keep_largest(qn, 2)), g))
            else:
                qc = p > 0.5
                variants["canon"].append(dice(qc, g))
                for t in thr:
                    thr[t].append(dice(p > t, g))
                q2 = keep_largest(qc, 2)
                variants["canon_k2"].append(dice(q2, g))
                variants["canon_k2_fill"].append(dice(fill_holes(q2), g))
    for k, v in variants.items():
        print(f"{k:16s} {np.mean(v):.4f}")
    for t, v in thr.items():
        print(f"canon thr {t:.2f}   {np.mean(v):.4f}")


if __name__ == "__main__":
    main()
