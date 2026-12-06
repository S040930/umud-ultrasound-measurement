"""Run the public reference APO model on the 418 FASC validation images.

The reference notebook needs an aponeurosis probability map to define PA/FL/MT
and the texture ROI.  Our own V4 APO checkpoint is not available locally, so the
public single-fold checkpoint (watehell/umud-r34-unet-weights) is used as a
fixed, external APO path for the borrowing study.  This is a study harness, not
a claim that the public APO model equals V4's.

Output: one float16 384x576 probability map per validation image plus meta.csv.
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST = os.path.join(ROOT, "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv")
CKPT = os.path.join(ROOT, "analysis/fasc_optimization/reference_checkpoint/archive-2/apo_resnet34_384x576_f0.pt")
OUT = os.path.join(ROOT, "analysis/fasc_optimization/remote_apo_val")
SIZE = (384, 576)  # H, W


def load_model():
    c = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    missing = model.load_state_dict({k: v.float() for k, v in c["state"].items()})
    model.eval()
    return model, tuple(c["size"]), missing


def read_gray(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g


@torch.no_grad()
def predict(model, size, gray):
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = torch.from_numpy(x)[None, None]
    p = torch.sigmoid(model(t))
    p = (p + torch.sigmoid(model(t.flip(-1))).flip(-1)) / 2
    return p[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    if args.limit:
        rows = rows[:args.limit]
    model, size, load = load_model()
    print("checkpoint size", size, "load", load)
    meta = []
    started = time.time()
    for i, r in enumerate(rows, 1):
        path = os.path.join(ROOT, r["image_path"])
        gray = read_gray(path)
        prob = predict(model, size, gray).astype(np.float16)
        stem = os.path.splitext(r["image_id"])[0]
        np.save(os.path.join(args.out, stem + ".npy"), prob)
        meta.append(dict(image_id=r["image_id"], stem=stem, h=gray.shape[0], w=gray.shape[1],
                         prob_h=prob.shape[0], prob_w=prob.shape[1]))
        if i % 50 == 0:
            print(f"{i}/{len(rows)} {time.time()-started:.1f}s", flush=True)
    with open(os.path.join(args.out, "meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print("wrote", len(meta), "to", args.out)


if __name__ == "__main__":
    main()
