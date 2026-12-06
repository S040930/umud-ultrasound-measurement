"""Controlled FASC validation proxy: same APO frame, same grid, many PA/FL estimators.

For every estimator the "ground truth" is the GT fascicle mask measured through
the SAME APO and the SAME estimator.  This isolates how sensitive each
estimator is to the model's fascicle errors; it cannot measure absolute
definition bias (only the two test anchors can).

Outputs a per-image CSV and a summary table.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import least_squares

from umud import geometry as G
from umud.paths import CACHE, TEST_DIR
import geom_ref as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
APO_DIR = ROOT / "analysis/fasc_optimization/remote_apo_val"
MM = 0.09


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def resize512(p):
    return np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                      .resize((512, 512), Image.Resampling.BILINEAR))


def segs_from(p_apo, p_fasc, **kw):
    """Return the per-segment matrix S=(depth, pa, length, fl_inner, fl_centre)."""
    apo = G.aponeuroses(p_apo, MM, MM, thr=kw.get("apo_thr", 0.5))
    if apo is None:
        return None
    sup, deep = apo
    rows = []
    for cx, cy, ang, L in G.fascicle_segments(p_fasc, MM, MM, thr=kw.get("thr", 0.5)):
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
        rows.append(((cy - ys) / max(yd - ys, 1e-6), pa, L, fi, fc))
    if not rows:
        return np.zeros((0, 5))
    return np.array(rows, dtype=float)


def wmed(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


def est(S, mode, at=0.9):
    if len(S) == 0:
        return np.nan
    dep, pa, L = S[:, 0], S[:, 1], S[:, 2]
    base = wmed(pa, L)
    if mode == "median":
        return base
    if mode.startswith("median_at"):
        th = float(mode.split("_at")[1])
        m = dep >= th
        return wmed(pa[m], L[m]) if m.sum() >= 3 else base
    if mode == "deep_half":
        m = dep > 0.5
        return wmed(pa[m], L[m]) if m.sum() >= 2 else base
    if mode == "deep_70":
        m = dep > 0.7
        return wmed(pa[m], L[m]) if m.sum() >= 2 else base
    if mode.startswith("fit"):
        th = float(mode.split("_at")[1])
        if len(S) < 5 or np.ptp(dep) < 0.2:
            return base
        w = np.sqrt(L)
        A = np.stack([dep, np.ones_like(dep)], 1)
        coef = np.linalg.lstsq(A * w[:, None], pa * w, rcond=None)[0]
        v = float(np.polyval(coef, th))
        if mode.startswith("fit_guard"):
            # reject extrapolation far beyond the observed PA range
            med = base
            if not (med - 10 <= v <= med + 10):
                return med
            if dep.max() < 0.55:
                return med
        if mode.startswith("fit_trim"):
            r = np.abs(A @ coef - pa)
            keep = r <= np.quantile(r, 0.8)
            if keep.sum() >= 5 and np.ptp(dep[keep]) >= 0.2:
                Ak, pk, wk = A[keep], pa[keep], w[keep]
                coef = np.linalg.lstsq(Ak * wk[:, None], pk * wk, rcond=None)[0]
                v = float(np.polyval(coef, th))
        if mode.startswith("fit_huber"):
            def fun(c):
                return (A @ c - pa) * w
            res = least_squares(fun, coef, loss="soft_l1", f_scale=1.5)
            v = float(np.polyval(res.x, th))
        if mode.startswith("fit_theil"):
            slopes = []
            for i in range(len(dep)):
                for j in range(i + 1, len(dep)):
                    if abs(dep[j] - dep[i]) > 1e-6:
                        slopes.append((pa[j] - pa[i]) / (dep[j] - dep[i]))
            if len(slopes) >= 3:
                k = float(np.median(slopes))
                b = float(np.median(pa - k * dep))
                v = k * th + b
        return v
    raise ValueError(mode)


def fl_est(S, mode, factor):
    if len(S) == 0:
        return np.nan
    L = S[:, 2]
    if mode == "inner":
        v = S[:, 3]
    elif mode == "centre":
        v = S[:, 4]
    elif mode == "min":
        v = np.minimum(S[:, 3], S[:, 4])
    elif mode == "max":
        v = np.maximum(S[:, 3], S[:, 4])
    elif mode == "agree":
        d = np.abs(S[:, 3] - S[:, 4])
        v = np.where(d <= 8, 0.5 * (S[:, 3] + S[:, 4]), S[:, 3])
    else:
        raise ValueError(mode)
    good = np.isfinite(v) & (v > 10) & (v < 300)
    if not good.any():
        return np.nan
    return wmed(v[good], L[good]) * factor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tversky", "box", "baseline", "refpub"])
    ap.add_argument("--out", default="val_proxy.csv")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    dirs = {
        "tversky": HERE / "valmaps/tversky",
        "box": HERE / "valmaps/box",
        "baseline": ROOT / "analysis/fasc_optimization/remote/probabilities",
        "refpub": ROOT / "analysis/fasc_optimization/reference_eval/probabilities",
        "e1b": ROOT / "analysis/fasc_optimization/remote/probabilities_e1b",
        "e3weak": ROOT / "analysis/fasc_optimization/remote/probabilities_e3weak",
    }

    recs = []
    for i, r in enumerate(rows, 1):
        name = r["image_id"]
        stem = Path(name).stem
        pa_map = resize512(np.load(APO_DIR / (stem + ".npy")).astype(np.float32))
        gt = mask512(ROOT / r["mask_path"])
        Sg = segs_from(pa_map, gt)
        if Sg is None:
            Sg = np.zeros((0, 5))
        for model in args.models:
            d = dirs[model]
            f = d / (stem + ".npy")
            if not f.exists():
                f = d / (name + ".npy")
            if not f.exists():
                continue
            if model in ("baseline", "refpub", "e1b", "e3weak"):
                pf = np.load(f).astype(np.float32)
            else:
                pf = np.load(f).astype(np.float32)
            Sp = segs_from(pa_map, pf)
            if Sp is None:
                Sp = np.zeros((0, 5))
            row = dict(image_id=name, model=model, n=len(Sp), n_gt=len(Sg))
            for mode in ("fit_at0.9", "fit_guard_at0.9", "fit_trim_at0.9",
                         "fit_huber_at0.9", "fit_theil_at0.9", "median",
                         "deep_half", "deep_70", "median_at0.6", "median_at0.7"):
                row["pa_" + mode] = est(Sp, mode)
                row["gtpa_" + mode] = est(Sg, mode)
            for mode in ("inner", "centre", "min", "max", "agree"):
                row["fl_" + mode] = fl_est(Sp, mode, 1.0 if mode == "inner" else 1.0)
                row["gtfl_" + mode] = fl_est(Sg, mode, 1.0)
            # calibrated variants
            row["fl_inner095"] = fl_est(Sp, "inner", 0.95)
            row["gtfl_inner095"] = fl_est(Sg, "inner", 0.95)
            row["fl_centre090"] = fl_est(Sp, "centre", 0.90)
            row["gtfl_centre090"] = fl_est(Sg, "centre", 0.90)
            recs.append(row)
        if i % 50 == 0:
            print(i, flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(HERE / args.out, index=False)
    print("wrote", HERE / args.out, df.shape)

    pa_modes = [c[3:] for c in df.columns if c.startswith("pa_")]
    fl_modes = [c[3:] for c in df.columns if c.startswith("fl_")]
    print("\nPA MAE (degrees) / official term:")
    for model in args.models:
        d = df[df.model == model]
        if not len(d):
            continue
        parts = []
        for m in pa_modes:
            e = (d["pa_" + m] - d["gtpa_" + m]).abs()
            parts.append(f"{m}:{e.mean():.3f}")
        print(f"  {model:9s} n={len(d):3d} " + "  ".join(parts))
    print("\nFL MAE (mm) / official term:")
    for model in args.models:
        d = df[df.model == model]
        if not len(d):
            continue
        parts = []
        for m in fl_modes:
            e = (d["fl_" + m] - d["gtfl_" + m]).abs()
            parts.append(f"{m}:{e.mean():.2f}")
        print(f"  {model:9s} n={len(d):3d} " + "  ".join(parts))

    print("\nproxy score (PA/6 + FL/12)/2, best PA x best FL:")
    for model in args.models:
        d = df[df.model == model]
        if not len(d):
            continue
        best = None
        for pm in pa_modes:
            for fm in fl_modes:
                s = (((d["pa_" + pm] - d["gtpa_" + pm]).abs() / 6).mean()
                     + ((d["fl_" + fm] - d["gtfl_" + fm]).abs() / 12).mean()) / 2
                if best is None or s < best[0]:
                    best = (s, pm, fm)
        s, pm, fm = best
        base = (((d["pa_fit_at0.9"] - d["gtpa_fit_at0.9"]).abs() / 6).mean()
                + ((d["fl_inner"] - d["gtfl_inner"]).abs() / 12).mean()) / 2
        print(f"  {model:9s} best {s:.4f} ({pm}, {fm})  current {base:.4f}")


if __name__ == "__main__":
    main()
