"""FL selection rules against the two known anchors and the validation proxy.

The host protocol says: "FL: three fascicles chosen to minimise extrapolation,
extended linearly to both aponeuroses."  The current pipeline uses a
length-weighted median over every valid segment, which is not that rule.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from umud import geometry as G
from umud.paths import CACHE, TEST_DIR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST = TEST_DIR
GT = pd.DataFrame({
    "image_id": ["IMG_00001.tif", "IMG_00002.tif"],
    "fl_mm": [79.423, 69.424],
})


def segment_table(pa_map, pf_map, mx, my):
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
        rows.append((L, (cy - ys) / max(yd - ys, 1e-6), pa, fi, fc))
    return np.array(rows, dtype=float) if rows else np.zeros((0, 5))


def rules(S, col):
    if len(S) == 0:
        return {}
    L = S[:, 0]
    fl = S[:, col]
    good = np.isfinite(fl) & (fl > 10) & (fl < 300)
    if not good.any():
        return {}
    L, fl = L[good], fl[good]
    vis = L / fl
    out = {
        "wmed": G._wmedian(fl, L),
        "mean": float(np.mean(fl)),
        "median": float(np.median(fl)),
        "top3L": float(np.mean(fl[np.argsort(-L)[:3]])),
        "top3vis": float(np.mean(fl[np.argsort(-vis)[:3]])),
        "top5vis": float(np.mean(fl[np.argsort(-vis)[:5]])),
        "wmed_vis": G._wmedian(fl, L * vis),
        "mean_vis50": float(np.mean(fl[vis >= 0.5])) if (vis >= 0.5).any() else np.nan,
        "wmed_vis50": G._wmedian(fl[vis >= 0.5], L[vis >= 0.5]) if (vis >= 0.5).any() else np.nan,
        "host3": float(np.mean(np.sort(fl[np.argsort(-vis)[:3]]))),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ours003")
    args = ap.parse_args()
    sc = pd.read_csv(CACHE / "scale_test.csv").set_index("image_id")
    files = sorted(TEST.glob("IMG_*"))
    rec = []
    for f in files:
        z = np.load(CACHE / args.tag / (f.name + ".npz"))
        apo = z["apo"].astype(np.float32)
        pf = z["fasc"].astype(np.float32)
        H0, W0 = [int(v) for v in z["shape"]]
        h, w = apo.shape
        mx = (W0 / w) / sc.sx[f.name]
        my = (H0 / h) / sc.sy[f.name]
        S = segment_table(apo, pf, mx, my)
        row = dict(image_id=f.name, n=0 if S is None else len(S))
        if S is not None:
            for col, name in ((3, "inner"), (4, "centre")):
                for k, v in rules(S, col).items():
                    row[f"{name}_{k}"] = v
        rec.append(row)
    df = pd.DataFrame(rec)
    df.to_csv(HERE / f"fl_rules_{args.tag}.csv", index=False)
    d = df.merge(GT, on="image_id")
    print("anchor FL errors:")
    for c in [c for c in df.columns if c not in ("image_id", "n", "fl_mm")]:
        e = (d[c] - d.fl_mm).abs()
        print(f"  {c:18s} mean {df[c].mean():6.2f}  anchor {e.mean():6.2f}  rows {[round(x,1) for x in d[c]]}")


if __name__ == "__main__":
    main()
