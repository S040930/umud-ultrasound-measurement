"""Save GT/prediction panels for a FASC or APO checkpoint on the clean val fold."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="fasc")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--stride", type=int, default=37)
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == args.task and r["split"] == "validation" and r["kept"] == "1"]
    d = np.load(ROOT / "artifacts/prep/clean_split" / f"{args.task}.npz")
    X, Y, split = d["X"], d["Y"], d["split"]
    va = np.nonzero(split == "validation")[0]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    builder = smp.UnetPlusPlus if ck.get("arch") == "unetplusplus" else smp.Unet
    m = builder(ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    print(f"{args.task} epoch {ck.get('epoch')} ckpt val_dice {ck.get('val_dice')}")

    idx = va[::max(1, len(va) // args.n)][:args.n]
    tiles = []
    for j in idx:
        x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
        g = Y[j] > 0
        q = p > 0.5
        img = cv2.cvtColor(X[j], cv2.COLOR_GRAY2BGR)
        gt = img.copy()
        gt[cv2.dilate(g.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 0, 255)
        pd = img.copy()
        pd[cv2.dilate(q.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 0, 0)
        hit = img.copy()
        hit[cv2.dilate((q & g).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 255)
        hit[cv2.dilate((q & ~g).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 0, 0)
        hit[cv2.dilate((~q & g).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 0, 255)
        tp = (q & g).sum()
        pr = tp / max(1, q.sum())
        rc = tp / max(1, g.sum())
        cv2.putText(hit, f"P {pr:.2f} R {rc:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(np.vstack([gt, pd, hit]))
    half = [cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2)) for t in tiles]
    out = np.hstack(half)
    cv2.imwrite(args.out, out)
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
