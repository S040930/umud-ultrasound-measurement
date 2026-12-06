"""Evaluate a checkpoint on the clean validation fold.

Reports per-image Dice on the 512x768 training grid and on the native mask
canvas (probability resized to the mask, threshold 0.5, mask > 127), plus a
breakdown by mask source size.  No TTA unless --flip is passed.

    python eval_native.py --task fasc --ckpt .../fasc_best.pt --name fasc_nat_e40
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["apo", "fasc"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = {r["image_id"]: r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == args.task and r["split"] == "validation" and r["kept"] == "1"}
    d = np.load(ROOT / "artifacts/prep/clean_split" / f"{args.task}.npz")
    X, Y, names, split = d["X"], d["Y"], d["names"], d["split"]
    va = np.nonzero(split == "validation")[0]
    if args.limit:
        va = va[:args.limit]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = smp.Unet(ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model = model.cuda().eval()
    print(f"{args.name}: epoch {ck.get('epoch')} val_dice(ckpt) {ck.get('val_dice')}", flush=True)

    recs = []
    for n, j in enumerate(va, 1):
        x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x)).float()
            if args.flip:
                p = (p + torch.sigmoid(model(x.flip(-1))).float().flip(-1)) / 2
        p = p.cpu().numpy()[0, 0]
        name = str(names[j])
        g = Y[j] > 0
        q = p > 0.5
        r = rows[name]
        mask = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        pn = cv2.resize(p, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
        gn = mask > 127
        recs.append(dict(image_id=name, dice=dice(q, g), dice_native=dice(pn, gn),
                         mask_w=mask.shape[1], mask_h=mask.shape[0],
                         n_pred=int(q.sum()), n_gt=int(g.sum())))
        if n % 100 == 0:
            print(f"infer {n}/{len(va)}", flush=True)

    dg = np.array([r["dice"] for r in recs])
    dn = np.array([r["dice_native"] for r in recs])
    out = ROOT / "analysis/fasc_optimization" / f"eval_{args.name}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    by_size = {}
    for r in recs:
        by_size.setdefault(f"{r['mask_w']}x{r['mask_h']}", []).append(r["dice"])
    summary = dict(name=args.name, task=args.task, n=len(recs),
                   dice=float(dg.mean()), dice_native=float(dn.mean()),
                   dice_median=float(np.median(dg)),
                   by_mask_size={k: [len(v), float(np.mean(v))] for k, v in sorted(by_size.items(), key=lambda kv: -len(kv[1]))})
    print(json.dumps(summary, indent=2), flush=True)
    (ROOT / "analysis/fasc_optimization" / f"eval_{args.name}.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
