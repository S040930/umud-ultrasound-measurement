"""Dump input / GT / prediction panels for the worst Apo validation images."""
import argparse
import csv

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
OUT = ROOT / "analysis/fasc_optimization/apo_fail_panels"


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", required=True, help="comma separated image ids")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {r["image_id"]: r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == "validation" and r["kept"] == "1"}
    d = np.load(ROOT / "artifacts/prep/clean_split_box" / "apo.npz")
    X, split, names = d["X"], d["split"], d["names"]
    j_by = {str(n): j for j, n in zip(np.nonzero(split == "validation")[0], names[np.nonzero(split == "validation")[0]])}
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    for iid in args.ids.split(","):
        r = rows[iid]
        j = j_by[iid]
        x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
        q = (cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        g = mask512(ROOT / r["mask_path"]).astype(np.uint8)
        img = cv2.resize(X[j], (512, 512), interpolation=cv2.INTER_AREA)
        img3 = np.stack([img] * 3, -1)
        gt3 = img3.copy(); gt3[g > 0] = (0.5 * gt3[g > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        pr3 = img3.copy(); pr3[q > 0] = (0.5 * pr3[q > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        # prediction contour on GT panel
        cnts, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(gt3, cnts, -1, (0, 0, 255), 1)
        pan = np.concatenate([img3, gt3, pr3], 1)
        cv2.putText(pan, iid, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(OUT / f"{iid.replace('.tif', '')}.png"), pan)
        print(iid, "gt frac", round(float(g.mean()), 4), "pred frac", round(float(q.mean()), 4),
              "rec", round(float((q & g).sum() / max(1, g.sum())), 3))


if __name__ == "__main__":
    main()
