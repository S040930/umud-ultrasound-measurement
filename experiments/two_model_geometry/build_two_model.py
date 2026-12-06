"""Build a submission from an APO map, a PA-source FASC map, and an FL-source FASC map.

This is a two-model combination in the sense the task asks for: each anatomical
quantity is produced by one model, and the two models are not averaged at the
probability or measurement level.  MT and PA come from the APO + PA model;
FL comes from the FL model, measured through the same APO curves.

Usage:
  python build_two_model.py NAME --apo ours003 --pa ours003 --fl ours003 \
      [--pa-at 0.9] [--fl-mode extend_inner|extend_centre|min] [--fl-factor 1.0]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from umud import geometry as G
from umud import scale as S
from umud.paths import CACHE, TEST_DIR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST = TEST_DIR
RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def load_map(tag, name):
    z = np.load(CACHE / tag / (name + ".npz"))
    return z["apo"].astype(np.float32), z["fasc"].astype(np.float32), tuple(int(v) for v in z["shape"])


def resize_to(p, shape):
    if p.shape == shape:
        return p
    import cv2
    return cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def measure_with(apo, pf, mx, my, **kw):
    return G.measure(apo, pf, mx, my, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--apo", default="ours003")
    ap.add_argument("--pa", default="ours003")
    ap.add_argument("--fl", default="ours003")
    ap.add_argument("--pa-at", type=float, default=0.9)
    ap.add_argument("--fl-mode", default="extend_inner")
    ap.add_argument("--fl-factor", type=float, default=1.0)
    ap.add_argument("--fl-col", default="", choices=["", "inner", "centre", "min"],
                    help="if set, ignore fl-mode and use this per-segment column")
    ap.add_argument("--pa-shrink", type=float, default=1.0,
                    help="for singleton runs, blend fit with weighted median: w*fit+(1-w)*median")
    ap.add_argument("--fl-run-pool", default="none", choices=["none", "mean", "median"],
                    help="pool FL across a dHash video run")
    args = ap.parse_args()

    files = sorted(TEST.glob("IMG_*"))
    sc = S.test_scales(files).set_index("image_id")
    runs_file = CACHE / "video_runs.npy"
    if not runs_file.exists():
        from umud.make_sub import video_runs
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(runs_file, video_runs(files))
    runs = np.load(runs_file)
    assert len(files) == len(runs)

    rows, segs_pa = [], []
    for f in files:
        apo, _, shape0 = load_map(args.apo, f.name)
        _, pf_pa, _ = load_map(args.pa, f.name)
        _, pf_fl, _ = load_map(args.fl, f.name)
        pf_pa = resize_to(pf_pa, apo.shape)
        pf_fl = resize_to(pf_fl, apo.shape)
        H0, W0 = shape0
        h, w = apo.shape
        mx = (W0 / w) / sc.sx[f.name]
        my = (H0 / h) / sc.sy[f.name]

        m_pa = measure_with(apo, pf_pa, mx, my, pa_at=args.pa_at,
                            fl_mode=args.fl_mode, fl_factor=args.fl_factor)
        m_med = measure_with(apo, pf_pa, mx, my, pa_at=args.pa_at, pa_mode="median",
                             fl_mode=args.fl_mode, fl_factor=args.fl_factor)
        m_fl = measure_with(apo, pf_fl, mx, my, pa_at=args.pa_at,
                            fl_mode=args.fl_mode, fl_factor=args.fl_factor)
        pa = m_pa["pa_deg"]
        fl = m_fl["fl_mm"]
        if args.fl_col:
            S = m_fl["segs"]
            if len(S):
                good = np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300)
                if good.any():
                    fl = G._wmedian(S[good, 3], S[good, 2]) * args.fl_factor
        rows.append(dict(image_id=f.name, pa_deg=pa, pa_fit=m_pa["pa_deg"],
                         pa_med=m_med["pa_deg"], fl_mm=fl, mt_mm=m_pa["mt_mm"],
                         ok=bool(m_pa["ok"] and m_fl["ok"])))
        segs_pa.append(m_pa["segs"])

    df = pd.DataFrame(rows)
    # PA video-run pooling, exactly as make_sub
    for r in np.unique(runs):
        idx = np.nonzero(runs == r)[0]
        if len(idx) == 1 and args.pa_shrink < 1.0:
            i = idx[0]
            fit, med = df.loc[i, "pa_fit"], df.loc[i, "pa_med"]
            if np.isfinite(fit) and np.isfinite(med):
                df.loc[i, "pa_deg"] = args.pa_shrink * fit + (1 - args.pa_shrink) * med
            elif np.isfinite(med):
                df.loc[i, "pa_deg"] = med
            continue
        S = np.concatenate([segs_pa[i] for i in idx]) if idx.size else np.zeros((0, 4))
        if len(S) >= 5 and np.ptp(S[:, 0]) >= 0.2:
            v = float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), args.pa_at))
            df.loc[idx, "pa_deg"] = v
    if args.fl_run_pool != "none":
        # same near-duplicate video runs; anatomy is static within a run
        df["_run"] = runs
        df["fl_mm"] = df.groupby("_run")["fl_mm"].transform(args.fl_run_pool)
        df.drop(columns="_run", inplace=True)
    for c, (lo, hi) in RANGES.items():
        df[c] = df[c].clip(lo, hi)

    out = ROOT / "submissions" / f"{args.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["image_id", "pa_deg", "fl_mm", "mt_mm"]].round(3).to_csv(out, index=False)
    print(df[["pa_deg", "fl_mm", "mt_mm"]].mean().round(3).to_dict(),
          "| fallback", int((~df.ok).sum()), "| wrote", out)


if __name__ == "__main__":
    main()
