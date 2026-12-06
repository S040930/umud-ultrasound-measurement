"""Evaluate the deployed B4 APO model on the same 210-image APO validation split."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
CKPT = ROOT / "server_export/checkpoints/apo_b4_fullw_e40_apo_best.pt"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/two_model_geometry"))
from umud import geometry as G


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def main():
    c = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = m.to(dev).eval()
    size = tuple(c["size"])
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["kept"] == "1" and r["split"] == "validation"]
    dices, mts, gts = [], [], []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            oh, ow = size
            x = cv2.resize(g, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            t = torch.from_numpy(x)[None, None].to(dev)
            p = torch.sigmoid(m(t)).float()[0, 0].cpu().numpy()
            p512 = np.asarray(Image.fromarray(p, mode="F").resize((512, 512), Image.Resampling.BILINEAR))
            gt = mask512(ROOT / r["mask_path"])
            pred = p512 > 0.5
            dices.append((2 * (pred & gt.astype(bool)).sum() + 1) / (pred.sum() + gt.sum() + 1))
            mts.append(G.measure(p512, np.zeros_like(p512), 0.09, 0.09).get("mt_mm", np.nan))
            gts.append(G.measure(gt, np.zeros_like(gt), 0.09, 0.09).get("mt_mm", np.nan))
            if i % 50 == 0:
                print(i, flush=True)
    d = np.array(dices); m_ = np.array(mts); g_ = np.array(gts)
    ok = np.isfinite(m_) & np.isfinite(g_)
    print(f"B4 n={len(d)} Dice {d.mean():.4f}  MT MAE {np.abs(m_[ok]-g_[ok]).mean():.3f}")


if __name__ == "__main__":
    main()
