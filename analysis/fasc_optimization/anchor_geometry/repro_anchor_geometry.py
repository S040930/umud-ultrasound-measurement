"""Reproduce PA/FL/MT on the only two images with known ground truth.

The two rows in umud-dataset/sample_submission.csv are the project's only
official measurements.  Every submission we have over-predicts MT by ~2.8 mm
and FL by 6-15 mm on those two rows.  This script reruns the exact 003
pipeline (APO B4 512x768 + Tversky FASC 384x576) on the two anchor images and
decomposes the MT error into candidate causes:

  * vertical inner-to-inner (current protocol)
  * vertical centre-to-centre
  * perpendicular distance between the fitted aponeuroses
  * scale implied by each measurement

Run from the repository root:
    python3 analysis/fasc_optimization/anchor_geometry/repro_anchor_geometry.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
EXPORT = ROOT
sys.path.insert(0, str(ROOT))

import segmentation_models_pytorch as smp  # noqa: E402
from umud import geometry  # noqa: E402

TEST = ROOT / "umud-dataset" / "test_images_v2" / "test_set_v2"
SCALE = ROOT / "cache" / "scale_test.csv"
APO_CK = ROOT / "checkpoints" / "apo_b4_fullw_e40_apo_best.pt"
FASC_CK = ROOT / "checkpoints" / "single_050_e40_tversky_fasc_f0.pt"
GT = {
    "IMG_00001.tif": dict(pa_deg=17.334, fl_mm=79.423, mt_mm=21.778),
    "IMG_00002.tif": dict(pa_deg=12.876, fl_mm=69.424, mt_mm=15.478),
}


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = ck.get("arch", "unet")
    fn = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    model = fn(ck["encoder"], **kw)
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model.eval()
    return model, tuple(ck.get("size", (512, 768))), ck.get("encoder")


@torch.no_grad()
def predict(model, size, gray):
    oh, ow = size
    x = cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = torch.from_numpy(x)[None, None]
    p = torch.sigmoid(model(t)).float()
    return p[0, 0].numpy()


def perpendicular_mt(sup, deep, slopes):
    lo, hi = geometry._shared_span(sup, deep)
    X = lo + np.array([0.2, 0.5, 0.8]) * (hi - lo)
    f = np.polyval(sup["fit"]["bot"], X)
    g = np.polyval(deep["fit"]["top"], X)
    vert = g - f
    out = {}
    for name, arrs in slopes.items():
        vals = []
        for x, v, s in zip(X, vert, arrs(X)):
            vals.append(v / np.sqrt(1 + s * s))
        out[name] = float(np.mean(vals))
    return out


def main():
    scale = {}
    for line in SCALE.read_text().splitlines()[1:]:
        parts = line.split(",")
        scale[parts[0]] = dict(layout=parts[1], sx=float(parts[4]), sy=float(parts[5]))

    apo, asz, aenc = load(APO_CK)
    fasc, fsz, fenc = load(FASC_CK)
    print("APO", aenc, asz, " FASC", fenc, fsz)

    for name, gt in GT.items():
        gray = cv2.imread(str(TEST / name), cv2.IMREAD_GRAYSCALE)
        H0, W0 = gray.shape
        p_apo = predict(apo, asz, gray)
        p_fasc = predict(fasc, fsz, gray)
        if p_fasc.shape != p_apo.shape:
            p_fasc = cv2.resize(p_fasc, (p_apo.shape[1], p_apo.shape[0]), interpolation=cv2.INTER_LINEAR)
        h, w = p_apo.shape
        sc = scale[name]
        mx = (W0 / w) / sc["sx"]
        my = (H0 / h) / sc["sy"]
        apo_bands = geometry.aponeuroses(p_apo, mx, my, thr=0.5)
        sup, deep = apo_bands
        print(f"\n== {name}  {W0}x{H0}  sx={sc['sx']:.3f} sy={sc['sy']:.3f}  mx={mx:.5f} my={my:.5f}")
        print("   GT", gt)
        if "pa_tex" in gt:
            pass

        # --- MT variants -------------------------------------------------
        mt_inner = geometry.muscle_thickness(sup, deep, "inner_vertical", (0.2, 0.5, 0.8))
        mt_centre = geometry.muscle_thickness(sup, deep, "centre_vertical", (0.2, 0.5, 0.8))
        mt_half = geometry.muscle_thickness(sup, deep, "centre_minus_half", (0.2, 0.5, 0.8))
        slopes = {
            "deep": lambda X: np.polyval(np.polyder(deep["fit"]["top"]), X),
            "mean": lambda X: 0.5 * (np.polyval(np.polyder(deep["fit"]["top"]), X)
                                    + np.polyval(np.polyder(sup["fit"]["bot"]), X)),
        }
        perp = perpendicular_mt(sup, deep, slopes)
        print("   MT inner=%.3f centre=%.3f half=%.3f  perp(deep)=%.3f perp(mean)=%.3f  GT=%.3f"
              % (mt_inner, mt_centre, mt_half, perp["deep"], perp["mean"], gt["mt_mm"]))
        print("   band thickness mm: sup=%.2f deep=%.2f  (px: %.1f / %.1f)"
              % (np.median(sup["bot"] - sup["top"]), np.median(deep["bot"] - deep["top"]),
                 np.median(sup["bot"] - sup["top"]) / my, np.median(deep["bot"] - deep["top"]) / my))
        print("   implied MT scale factor (GT/pred): inner=%.4f centre=%.4f perp=%.4f"
              % (gt["mt_mm"] / mt_inner, gt["mt_mm"] / mt_centre, gt["mt_mm"] / perp["mean"]))

        # --- FL / PA variants -------------------------------------------
        variants = [
            dict(),
            dict(fl_select="top3"),
            dict(fl_select="visible"),
            dict(fl_mode="avg"),
            dict(fl_mode="mt_over_sin"),
            dict(fl_mode="extend_centre"),
        ]
        print("   %-45s %8s %8s" % ("FL variant", "FL", "PA"))
        for kw in variants:
            try:
                m = geometry.measure(p_apo, p_fasc, mx, my, **kw)
            except Exception as e:  # noqa: BLE001
                print("   %-45s FAIL %s" % (kw, e))
                continue
            print("   %-45s %8.3f %8.3f   GT %8.3f %8.3f  (FL GT/pred %.4f)"
                  % (kw, m["fl_mm"], m["pa_deg"], gt["fl_mm"], gt["pa_deg"], gt["fl_mm"] / m["fl_mm"]))


if __name__ == "__main__":
    main()
