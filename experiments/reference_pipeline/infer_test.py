"""Run the public single-fold APO/FASC models on the 309 test images.

Same preprocessing and flip TTA as the public notebook: cv2 grayscale,
INTER_AREA to 384x576 (HxW), divide by 255.  Probability maps are cached as
float16 npz so geometry/texture variants can be rebuilt without re-running the
networks.
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

HERE = Path(__file__).resolve().parent
CKPT = Path(__file__).resolve().parents[2] / "analysis/fasc_optimization/reference_checkpoint/archive-2"
TEST = Path(__file__).resolve().parents[2] / "umud-dataset/test_images_v2/test_set_v2"
OUT = HERE / "cache" / "test_ref"


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    return m.cuda().eval(), tuple(c["size"])


@torch.no_grad()
def predict(model, size, gray):
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = torch.from_numpy(x)[None, None].cuda()
    p = torch.sigmoid(model(t))
    p = (p + torch.sigmoid(model(t.flip(-1))).flip(-1)) / 2
    return p[0, 0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    apo, apo_size = load(CKPT / "apo_resnet34_384x576_f0.pt")
    fasc, fasc_size = load(CKPT / "fasc_resnet34_384x576_f0.pt")
    files = sorted(TEST.glob("IMG_*"))
    if args.limit:
        files = files[:args.limit]
    started = time.time()
    for i, f in enumerate(files, 1):
        dest = OUT / (f.name + ".npz")
        if dest.exists():
            continue
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(f)
        pa = predict(apo, apo_size, g).astype(np.float16)
        pf = predict(fasc, fasc_size, g).astype(np.float16)
        np.savez_compressed(dest, apo=pa, fasc=pf, shape=np.array(g.shape))
        if i % 50 == 0:
            print(f"{i}/{len(files)} {time.time()-started:.1f}s", flush=True)
    print("done", len(files), f"{time.time()-started:.1f}s")


if __name__ == "__main__":
    main()
