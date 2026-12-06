"""Build test submissions with the reference notebook's borrowed components.

Two sources:
  ref  -- public single-fold APO+FASC maps, full reference geometry.
  v5   -- an existing V5 submission CSV; only PA is changed by texture fusion.

Texture PA is fused only when its projection peak is prominent enough
(`--gate`); the validation study found w=0.25 with a gate around 4 to be the
best trade-off.  The FL sine auxiliary is available as an option but was
negative on the 418-image study, so it defaults to zero.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import refgeom
import reftexture

HERE = Path(__file__).resolve().parent
TEST = Path(__file__).resolve().parents[2] / "umud-dataset/test_images_v2/test_set_v2"
CACHE = HERE / "cache"
RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def load_scales():
    df = pd.read_csv(CACHE / "scale_test.csv").set_index("image_id")
    return df


def read_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g


def texture_for(f, sc, apo):
    sx, sy = float(sc.sx), float(sc.sy)
    if not (np.isfinite(sx) and np.isfinite(sy) and sx > 0 and sy > 0 and apo is not None):
        return None
    return reftexture.texture_angle_conf(read_gray(f), sx, sy, apo)


def fuse_pa(pa, tex, w, gate):
    if tex is None or w <= 0 or not tex.get("ok"):
        return pa, False
    if not (np.isfinite(tex["peak_ratio"]) and tex["peak_ratio"] >= gate):
        return pa, False
    return float(np.clip((1 - w) * pa + w * tex["pa"], 5, 45)), True


def build_ref(w_tex, gate, fl_sin_w, maps_tag="test_ref"):
    sc = load_scales()
    files = sorted(TEST.glob("IMG_*"))
    rows = []
    for f in files:
        z = np.load(CACHE / maps_tag / (f.name + ".npz"))
        pa_map, pf_map = z["apo"].astype(np.float32), z["fasc"].astype(np.float32)
        H0, W0 = [int(v) for v in z["shape"]]
        h, w = pa_map.shape
        s = sc.loc[f.name]
        mx, my = (W0 / w) / s.sx, (H0 / h) / s.sy
        m = refgeom.measure(pa_map, pf_map, mx, my)
        apo = m.pop("apo", None)
        tex = texture_for(f, s, apo)
        pa, used = fuse_pa(m["pa_deg"], tex, w_tex, gate)
        fl = m["fl_mm"]
        if fl_sin_w > 0:
            fl = (1 - fl_sin_w) * fl + fl_sin_w * (m["mt_mm"] / np.sin(np.radians(np.clip(pa, 5, 45))))
        rows.append(dict(image_id=f.name, pa_deg=pa, fl_mm=fl, mt_mm=m["mt_mm"],
                         ok=m["ok"], tex_used=used,
                         tex_conf=(tex or {}).get("peak_ratio", np.nan),
                         tex_pa=(tex or {}).get("pa", np.nan)))
    return pd.DataFrame(rows)


def build_v5(csv_path, w_tex, gate):
    sc = load_scales()
    base = pd.read_csv(csv_path).set_index("image_id")
    files = sorted(TEST.glob("IMG_*"))
    rows = []
    for f in files:
        s = sc.loc[f.name]
        z = np.load(CACHE / "test_ref" / (f.name + ".npz"))
        H0, W0 = [int(v) for v in z["shape"]]
        pa_map = z["apo"].astype(np.float32)
        h, w = pa_map.shape
        mx, my = (W0 / w) / s.sx, (H0 / h) / s.sy
        apo = refgeom.aponeuroses(pa_map, mx, my, merge_mm=refgeom.DEFAULT["merge_mm"],
                                  min_gap_mm=refgeom.DEFAULT["min_gap_mm"],
                                  min_rel_extent=refgeom.DEFAULT["apo_min_rel_extent"])
        tex = texture_for(f, s, apo)
        b = base.loc[f.name]
        pa, used = fuse_pa(float(b.pa_deg), tex, w_tex, gate)
        rows.append(dict(image_id=f.name, pa_deg=pa, fl_mm=float(b.fl_mm), mt_mm=float(b.mt_mm),
                         tex_used=used, tex_conf=(tex or {}).get("peak_ratio", np.nan),
                         tex_pa=(tex or {}).get("pa", np.nan)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["ref", "v5"], default="ref")
    ap.add_argument("--maps", default="test_ref")
    ap.add_argument("--v5-csv", default=str(Path(__file__).resolve().parents[2] / "analysis/fasc_optimization/v5_submission.csv"))
    ap.add_argument("--w-tex", type=float, default=0.0)
    ap.add_argument("--gate", type=float, default=4.0)
    ap.add_argument("--fl-sin-w", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = (build_ref(args.w_tex, args.gate, args.fl_sin_w, args.maps) if args.source == "ref"
          else build_v5(args.v5_csv, args.w_tex, args.gate))
    df["pa_deg"] = df.pa_deg.clip(*RANGES["pa_deg"])
    df["fl_mm"] = df.fl_mm.clip(*RANGES["fl_mm"])
    df["mt_mm"] = df.mt_mm.clip(*RANGES["mt_mm"])
    out = HERE / "submissions" / args.out
    out.parent.mkdir(exist_ok=True)
    df[["image_id", "pa_deg", "fl_mm", "mt_mm"]].round(3).to_csv(out, index=False)
    diag = out.with_name(out.stem + "_diag.csv")
    df.to_csv(diag, index=False)
    print(df[["pa_deg", "fl_mm", "mt_mm"]].describe().round(2).to_string())
    if "tex_used" in df:
        print("texture used:", int(df.tex_used.sum()), "/", len(df))
    print("wrote", out)


if __name__ == "__main__":
    main()
