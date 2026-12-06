"""Compare the project's geometry against the public notebook's LB-calibrated
geometry on the same 309 test probability maps, with correct video-run pooling.

Reference protocol (public notebook, LB 0.336):
  per-image PA = length-weighted median, then every dHash run (singletons
  included) is replaced by a depth fit at 0.9 when the fit is valid.
Project protocol (003, LB 0.33131):
  per-image PA = depth fit when valid, else weighted median; then run pooling.
The two only differ on multi-frame runs, where both pool; on single frames the
project applies the depth fit and the reference does too (through the run loop).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from umud import geometry as G
from umud.paths import CACHE, TEST_DIR
import geom_ref as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST = TEST_DIR

GT = pd.DataFrame({
    "image_id": ["IMG_00001.tif", "IMG_00002.tif"],
    "pa_deg": [17.334, 12.876],
    "fl_mm": [79.423, 69.424],
    "mt_mm": [21.778, 15.478],
})


def pool_pa(pa_col, segs, runs, at=0.9):
    """Reference run pool: every run (including singleton) uses the depth fit."""
    out = np.array(pa_col, dtype=float)
    for r in np.unique(runs):
        idx = np.nonzero(runs == r)[0]
        S = np.concatenate([segs[i] for i in idx]) if idx.size else np.zeros((0, 4))
        if len(S) >= 5 and np.ptp(S[:, 0]) >= 0.2:
            v = float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), at))
            out[idx] = v
    return out


def seg_fls(pa_map, pf_map, mx, my):
    """Per-segment inner and centre FL for the same fascicle set."""
    apo = G.aponeuroses(pa_map, mx, my)
    if apo is None:
        return None
    sup, deep = apo
    rows = []
    for cx, cy, ang, L in G.fascicle_segments(pf_map, mx, my):
        ys, yd = np.polyval(sup["fit"]["c"], cx), np.polyval(deep["fit"]["c"], cx)
        if not (ys - 2 < cy < yd + 2):
            continue
        pa = abs(((ang - G._slope_deg(deep["fit"]["c"], np.clip(cx, deep["lo"], deep["hi"]))) + 90) % 180 - 90)
        if not (2 < pa < 60):
            continue
        p1i = G._intersect(cx, cy, ang, sup["fit"]["bot"])
        p2i = G._intersect(cx, cy, ang, deep["fit"]["top"])
        p1c = G._intersect(cx, cy, ang, sup["fit"]["c"])
        p2c = G._intersect(cx, cy, ang, deep["fit"]["c"])
        fi = np.linalg.norm(p1i - p2i) if p1i is not None and p2i is not None else np.nan
        fc = np.linalg.norm(p1c - p2c) if p1c is not None and p2c is not None else np.nan
        rows.append((cx, cy, ang, L, fi, fc))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ours003")
    ap.add_argument("--out", default="measures_ours003.csv")
    args = ap.parse_args()

    sc = pd.read_csv(CACHE / "scale_test.csv").set_index("image_id")
    runs = np.load(CACHE / "video_runs.npy")
    files = sorted(TEST.glob("IMG_*"))
    assert len(files) == len(runs)

    rec = []
    for k, f in enumerate(files):
        z = np.load(CACHE / args.tag / (f.name + ".npz"))
        pa_map = z["apo"].astype(np.float32)
        pf_map = z["fasc"].astype(np.float32)
        H0, W0 = [int(v) for v in z["shape"]]
        h, w = pa_map.shape
        mx = (W0 / w) / sc.sx[f.name]
        my = (H0 / h) / sc.sy[f.name]

        m = G.measure(pa_map, pf_map, mx, my)
        r = R.measure(pa_map, pf_map, mx, my, mt_mode="ref",
                      fl_mode="extend_centre", fl_factor=0.9,
                      pa_mode="median")
        rec.append(dict(
            image_id=f.name,
            pa_cur=m["pa_deg"], fl_cur=m["fl_mm"], mt_cur=m["mt_mm"],
            pa_ref_med=r["pa_deg"], fl_ref=r["fl_mm"], mt_ref=r["mt_mm"],
            ok=bool(m["ok"] and r["ok"]), n=len(m["segs"]),
            segs=m["segs"], rsegs=r["segs"],
            rows=seg_fls(pa_map, pf_map, mx, my),
        ))
        if (k + 1) % 100 == 0:
            print(k + 1, flush=True)

    df = pd.DataFrame(rec)
    df["pa_cur_pool"] = pool_pa(df.pa_cur, df.segs, runs)
    df["pa_ref_pool"] = pool_pa(df.pa_ref_med, df.rsegs, runs)
    df["fl_avg"] = 0.5 * (df.fl_cur + df.fl_ref)
    # segment-level union/consensus FL variants
    def agg_fls(rows, mode):
        if not rows:
            return np.nan
        v = [(x[3], x[4], x[5]) for x in rows if np.isfinite(x[4]) and 10 < x[4] < 300]
        if not v:
            return np.nan
        w = np.array([x[0] for x in v])
        if mode == "inner":
            return G._wmedian(np.array([x[1] for x in v]), w)
        if mode == "centre":
            return G._wmedian(np.array([x[2] for x in v]), w) * 0.9
        if mode == "min":
            return G._wmedian(np.minimum(np.array([x[1] for x in v]),
                                         np.array([x[2] for x in v]) * 0.9), w)
        if mode == "max":
            return G._wmedian(np.maximum(np.array([x[1] for x in v]),
                                         np.array([x[2] for x in v]) * 0.9), w)
        if mode == "agree":
            a = np.array([x[1] for x in v]); b = np.array([x[2] for x in v]) * 0.9
            d = np.abs(a - b)
            return G._wmedian(np.where(d <= 8, 0.5 * (a + b), a), w)
        raise ValueError(mode)

    for mode in ("inner", "centre", "min", "max", "agree"):
        df["fl_" + mode] = [agg_fls(rows, mode) for rows in df.rows]

    df.drop(columns=["segs", "rsegs", "rows"]).to_csv(HERE / args.out, index=False)
    print("wrote", HERE / args.out, df.shape)

    variants = {"current(003)": ("pa_cur_pool", "fl_cur", "mt_cur"),
                "reference": ("pa_ref_pool", "fl_ref", "mt_ref"),
                "ref FL only": ("pa_cur_pool", "fl_ref", "mt_cur"),
                "ref MT only": ("pa_cur_pool", "fl_cur", "mt_ref"),
                "FL inner": ("pa_cur_pool", "fl_inner", "mt_cur"),
                "FL centre": ("pa_cur_pool", "fl_centre", "mt_cur"),
                "FL min": ("pa_cur_pool", "fl_min", "mt_cur"),
                "FL max": ("pa_cur_pool", "fl_max", "mt_cur"),
                "FL agree": ("pa_cur_pool", "fl_agree", "mt_cur"),
                "FL avg": ("pa_cur_pool", "fl_avg", "mt_cur")}
    print("\nmeans and anchor errors (score term = (PA/6+FL/12+MT/3)/3):")
    for name, (pc, fc, mc) in variants.items():
        d = df[["image_id", pc, fc, mc]].merge(GT, on="image_id")
        epa = (d[pc] - d.pa_deg).abs().mean()
        efl = (d[fc] - d.fl_mm).abs().mean()
        emt = (d[mc] - d.mt_mm).abs().mean()
        print(f"{name:14s} mean PA {df[pc].mean():5.2f} FL {df[fc].mean():6.2f} MT {df[mc].mean():5.2f} | "
              f"anchor PA {epa:4.2f} FL {efl:5.2f} MT {emt:4.2f} -> {(epa/6+efl/12+emt/3)/3:.4f}")


if __name__ == "__main__":
    main()
