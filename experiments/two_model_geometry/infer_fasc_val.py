"""Infer one FASC checkpoint on the 418-image validation fold, save 512 maps.

Usage: python infer_fasc_val.py --ckpt PATH --name NAME
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from umud.paths import CACHE, TEST_DIR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1,
                 classes=int(c.get("classes", 1)))
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    return m, tuple(c["size"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    from umud.infer import pick_device
    dev = pick_device(args.device)
    model, size = load(args.ckpt)
    model = model.to(dev).eval()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    out = HERE / "valmaps" / args.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.name}: {len(rows)} rows, size {size}, device {dev}", flush=True)
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            dest = out / (r["image_id"] + ".npy")
            if dest.exists():
                continue
            g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            oh, ow = size
            x = cv2.resize(g, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            t = torch.from_numpy(x)[None, None].to(dev)
            p = torch.sigmoid(model(t)).float()[0, 0].cpu().numpy()
            p512 = np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                              .resize((512, 512), Image.Resampling.BILINEAR))
            np.save(dest, p512.astype(np.float16))
            if i % 50 == 0:
                print(i, flush=True)
    print("done ->", out, flush=True)


if __name__ == "__main__":
    main()
