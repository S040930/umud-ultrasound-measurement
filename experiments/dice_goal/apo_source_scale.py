"""Per-source inference-scale check for Apo (train and validation).

The 1152x864 source is the largest and weakest validation group.  A fully
convolutional model can be run at 1.25x and its probability resized to the
canonical 512x512 grid; this script measures that per native mask size on the
TRAIN split (where a rule may be chosen) and on validation (honest check).

    python apo_source_scale.py --ckpt .../apo_b4_cont20/apo_best.pt --split train
"""
import argparse
import csv
from collections import defaultdict

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
SCALES = [(512, 704), (640, 880)]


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
    ap.add_argument("--split", default="train", choices=["train", "validation"])
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == args.split and r["kept"] == "1"]
    d = np.load(ROOT / args.prep / "apo.npz")
    X, split, names = d["X"], d["split"], d["names"]
    idx = np.nonzero(split == args.split)[0][::args.stride]
    by_name = {r["image_id"]: r for r in rows}
    idx = [j for j in idx if str(names[j]) in by_name]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()

    res = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for n, j in enumerate(idx, 1):
            r = by_name[str(names[j])]
            g, shape = mask512(ROOT / r["mask_path"])
            key = f"{shape[1]}x{shape[0]}"
            for (h, w) in SCALES:
                img = cv2.resize(X[j], (w, h), interpolation=cv2.INTER_AREA)
                x = torch.from_numpy(img.astype(np.float32) / 255)[None, None].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
                q = cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5
                res[key][f"{h}x{w}"].append(dice(q, g))
            if n % 100 == 0:
                print(f"{n}/{len(idx)}", flush=True)
    print(f"{args.split}: per-source canonical Dice")
    for k in sorted(res, key=lambda k: -len(res[k])):
        v = res[k]
        print(f"{k:>10} n={len(v[str(SCALES[0][0])+'x'+str(SCALES[0][1])]):>4} " +
              "  ".join(f"{s} {np.mean(v[s]):.4f}" for s in v))
    allv = {s: np.mean([x for k in res for x in res[k][s]]) for s in res[k]}
    print("overall", {s: round(float(v), 5) for s, v in allv.items()})


if __name__ == "__main__":
    main()
