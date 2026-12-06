"""Validate MT on the APO validation split with the deployed B4 model.

Feeds the model at its training geometry (512x768), maps the probability to the
512x512 canonical grid, and compares against the GT mask measured with the same
geometry.  Also records band thickness so a conditional correction can be
tested instead of a global shift (which the LB probes already rejected).
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from PIL import Image

from umud import geometry as G
from umud.paths import CACHE, TEST_DIR
import geom_ref as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
CKPT = ROOT / "checkpoints/apo_b4_fullw_e40_apo_best.pt"
MM = 0.09


def load():
    c = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = smp.Unet(c["encoder"], encoder_weights=None, in_channels=1, classes=1)
    m.load_state_dict({k: v.float() for k, v in c["state"].items()})
    return m, tuple(c["size"])


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def resize512(p):
    return np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                      .resize((512, 512), Image.Resampling.BILINEAR))


def mt_info(prob, mode="inner_vertical"):
    m = G.measure(prob, np.zeros_like(prob), MM, MM)
    apo = G.aponeuroses(prob, MM, MM)
    if apo is None:
        return m.get("mt_mm", np.nan), np.nan, np.nan
    sup, deep = apo
    ts = float(np.median(sup["bot"] - sup["top"]))
    td = float(np.median(deep["bot"] - deep["top"]))
    if mode == "inner_vertical":
        mt = m.get("mt_mm", np.nan)
    elif mode == "centre_minus_half":
        mt = G.muscle_thickness(sup, deep, "centre_minus_half", (0.2, 0.5, 0.8))
    elif mode == "ref":
        c = R.measure(prob, np.zeros_like(prob), MM, MM, mt_mode="ref")
        mt = c["mt_mm"]
    else:
        raise ValueError(mode)
    return mt, ts, td


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, size = load()
    model = model.to(dev).eval()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "apo" and r["split"] == "validation" and r["kept"] == "1"]
    print(f"{len(rows)} APO validation images, model size {size}", flush=True)
    recs = []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            oh, ow = size
            x = cv2.resize(g, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            t = torch.from_numpy(x)[None, None].to(dev)
            p = torch.sigmoid(model(t)).float()[0, 0].cpu().numpy()
            p512 = resize512(p)
            gt = mask512(ROOT / r["mask_path"])
            mt_pred, ts, td = mt_info(p512, "inner_vertical")
            mt_ref, _, _ = mt_info(p512, "ref")
            mt_cmh, _, _ = mt_info(p512, "centre_minus_half")
            mt_gt, _, _ = mt_info(gt, "inner_vertical")
            recs.append(dict(image_id=r["image_id"], w=g.shape[1], h=g.shape[0],
                             mt_pred=mt_pred, mt_gt=mt_gt, mt_ref=mt_ref, mt_cmh=mt_cmh,
                             t_sup=ts, t_deep=td, t_sum=ts + td,
                             resid=mt_pred - mt_gt))
            if i % 50 == 0:
                print(i, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(HERE / "val_mt_b4.csv", index=False)
    ok = df.dropna(subset=["mt_pred", "mt_gt"])
    e = (ok.mt_pred - ok.mt_gt).abs()
    print(f"n={len(ok)} MT MAE {e.mean():.3f} mm  med {e.median():.3f}  p90 {e.quantile(.9):.3f}  "
          f"corr {np.corrcoef(ok.mt_pred, ok.mt_gt)[0,1]:.4f}")
    print("GT mean", round(ok.mt_gt.mean(), 2), "pred mean", round(ok.mt_pred.mean(), 2))
    print("corr(resid, t_sum)", round(np.corrcoef(ok.resid, ok.t_sum)[0, 1], 3),
          "corr(resid, mt_gt)", round(np.corrcoef(ok.resid, ok.mt_gt)[0, 1], 3))
    for c in ["mt_ref", "mt_cmh"]:
        d = (ok[c] - ok.mt_gt).abs()
        print(f"{c}: MAE {d.mean():.3f}  bias {(ok[c]-ok.mt_gt).mean():+.3f}")


if __name__ == "__main__":
    main()
