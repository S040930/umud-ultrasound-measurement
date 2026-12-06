"""Validation study: texture PA and FL sine mixing on the 418 FASC images.

Everything is computed on the common 512x512 grid.  Physical units use a fixed
0.09 mm/pixel approximation (512 px ~= 46 mm), so length thresholds and the
texture resampling follow the reference notebook's millimetre settings.  PA is
therefore in the same (isotropic, 512-grid) space for GT, segmentation and
texture; a global mm/pixel factor does not change any of the PA comparisons.

GT PA/FL/MT come from the annotated masks through the reference geometry.  The
APO bands come from the public single-fold APO model (our V4 checkpoint is not
available locally); this is a study harness, not a claim that the public APO
model equals V4's.

Outputs one row per image to analysis/fasc_optimization/texture_study.csv.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

import refgeom
import reftexture

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MANIFEST = os.path.join(ROOT, "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv")
APO_DIR = os.path.join(ROOT, "analysis/fasc_optimization/remote_apo_val")
BASE_DIR = os.path.join(ROOT, "analysis/fasc_optimization/remote/probabilities")
REF_DIR = os.path.join(ROOT, "analysis/fasc_optimization/reference_eval/probabilities")
OUT = os.path.join(ROOT, "analysis/fasc_optimization/texture_study.csv")
MM_PER_PX = 0.09


def mask_array(path, size=(512, 512)):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize(size, mode))
        return a > (0 if mode == Image.Resampling.BOX else 127)


def resize_prob(p, size=(512, 512)):
    return np.asarray(Image.fromarray(p.astype(np.float32), mode="F").resize(size, Image.Resampling.BILINEAR))


def resize_gray(path, size=(512, 512)):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(size, Image.Resampling.BILINEAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    if args.limit:
        rows = rows[:args.limit]
    m = MM_PER_PX
    out = []
    for i, r in enumerate(rows, 1):
        stem = os.path.splitext(r["image_id"])[0]
        p_apo = resize_prob(np.load(os.path.join(APO_DIR, stem + ".npy"), allow_pickle=False).astype(np.float32))
        p_base = np.load(os.path.join(BASE_DIR, stem + ".npy"), allow_pickle=False).astype(np.float32)
        p_ref = np.load(os.path.join(REF_DIR, stem + ".npy"), allow_pickle=False).astype(np.float32)
        p_gt = mask_array(os.path.join(ROOT, r["mask_path"]))
        gray = resize_gray(os.path.join(ROOT, r["image_path"]))

        apo = refgeom.aponeuroses(p_apo, m, m, merge_mm=refgeom.DEFAULT["merge_mm"],
                                  min_gap_mm=refgeom.DEFAULT["min_gap_mm"],
                                  min_rel_extent=refgeom.DEFAULT["apo_min_rel_extent"])
        rec = dict(image_id=r["image_id"], group_id=r["group_id"], apo_ok=apo is not None)
        for name, p in (("gt", p_gt), ("base", p_base), ("ref", p_ref)):
            z = refgeom.measure(p_apo, p, m, m)
            rec.update({f"{name}_ok": z["ok"], f"{name}_pa": z.get("pa_deg", np.nan),
                        f"{name}_fl": z.get("fl_mm", np.nan), f"{name}_mt": z.get("mt_mm", np.nan),
                        f"{name}_n": int(len(z["segs"]))})
        rec["tex_ok"] = False
        rec["tex_pa"] = np.nan
        if apo is not None:
            t = reftexture.texture_angle_conf(gray, 1.0 / m, 1.0 / m, apo, r=1.0 / m)
            rec.update({"tex_ok": t["ok"], "tex_pa": t["pa"], "tex_angle": t["angle"],
                        "tex_best": t["best"], "tex_second": t["second"], "tex_median": t["median"],
                        "tex_peak_ratio": t["peak_ratio"], "tex_peak_gap": t["peak_gap"],
                        "tex_roi_std": t["roi_std"], "tex_roi_n": t["roi_n"]})
        out.append(rec)
        if i % 50 == 0:
            print(i, len(rows), flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", len(out), args.out)


if __name__ == "__main__":
    main()
