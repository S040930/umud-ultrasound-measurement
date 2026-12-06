"""Where does the FASC model differ from the 1-px label, and which part reaches PA/FL?

For each validation image:
  * build GT and predicted segment tables (same APO, same grid)
  * match GT segments to predicted segments by midpoint distance + angle
  * report detection, angle error, extra segments
  * image-level PA/FL under four segment sets:
      pred              - what the pipeline uses
      pred_angle_oracle - pred selection/positions, GT angle for matched segments
      gt_detected       - GT segments that were detected (selection-oracle)
      gt                - all GT segments (upper bound)
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from umud import geometry as G
from umud.paths import CACHE, TEST_DIR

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


def table(pa_map, pf, sup, deep):
    rows = []
    for cx, cy, ang, L in G.fascicle_segments(pf, MM, MM):
        ys, yd = np.polyval(sup["fit"]["c"], cx), np.polyval(deep["fit"]["c"], cx)
        if not (ys - 2 < cy < yd + 2):
            continue
        pa = abs(((ang - G._slope_deg(deep["fit"]["c"], np.clip(cx, deep["lo"], deep["hi"]))) + 90) % 180 - 90)
        if not (2 < pa < 60):
            continue
        p1i = G._intersect(cx, cy, ang, sup["fit"]["bot"])
        p2i = G._intersect(cx, cy, ang, deep["fit"]["top"])
        fi = np.linalg.norm(p1i - p2i) if p1i is not None and p2i is not None else np.nan
        rows.append((cx, cy, ang, L, (cy - ys) / max(yd - ys, 1e-6), pa, fi))
    return np.array(rows, dtype=float) if rows else np.zeros((0, 7))


def pa_fit(S, at=0.9):
    if len(S) == 0:
        return 15.0
    S = S[:, [4, 5, 3]]  # depth, pa, length
    ok = np.isfinite(S[:, 0]) & np.isfinite(S[:, 1]) & np.isfinite(S[:, 2]) & (S[:, 2] > 0)
    S = S[ok]
    if len(S) == 0:
        return 15.0
    if len(S) < 5 or np.ptp(S[:, 0]) < 0.2:
        return G._wmedian(S[:, 1], S[:, 2])
    return float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), at))


def fl_wmed(S):
    if len(S) == 0:
        return 70.0
    good = np.isfinite(S[:, 6]) & (S[:, 6] > 10) & (S[:, 6] < 300)
    if not good.any():
        return 70.0
    return G._wmedian(S[good, 6], S[good, 3])


def angdiff(a, b):
    return abs((a - b + 90) % 180 - 90)


def match(gt, pred, max_d_mm=1.35, max_ang=15.0):
    m = {}
    used = set()
    for i, g in enumerate(gt):
        d = np.hypot(pred[:, 0] - g[0], pred[:, 1] - g[1]) if len(pred) else np.array([])
        da = np.array([angdiff(p[2], g[2]) for p in pred]) if len(pred) else np.array([])
        cand = [(d[j], j) for j in range(len(pred)) if d[j] <= max_d_mm and da[j] <= max_ang and j not in used]
        if cand:
            j = min(cand)[1]
            m[i] = j
            used.add(j)
    return m


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    dirs = {"tversky": HERE / "valmaps/tversky", "box": HERE / "valmaps/box",
            "refpub": ROOT / "analysis/fasc_optimization/reference_eval/probabilities"}
    recs = []
    for k, r in enumerate(rows, 1):
        name = r["image_id"]
        stem = Path(name).stem
        pa_map = resize512(np.load(APO_DIR / (stem + ".npy")).astype(np.float32))
        apo = G.aponeuroses(pa_map, MM, MM)
        if apo is None:
            continue
        sup, deep = apo
        gt = mask512(ROOT / r["mask_path"])
        Gt = table(pa_map, gt, sup, deep)
        for model, d in dirs.items():
            f = d / (stem + ".npy")
            if not f.exists():
                f = d / (name + ".npy")
            if not f.exists():
                continue
            pf = np.load(f).astype(np.float32)
            if pf.shape != (512, 512):
                pf = resize512(pf)
            P = table(pa_map, pf, sup, deep)
            m = match(Gt, P)
            matched = len(m)
            ang_err = [angdiff(P[j, 2], Gt[i, 2]) for i, j in m.items()]
            # image-level PA/FL under different segment sets
            pa_pred, fl_pred = pa_fit(P), fl_wmed(P)
            pa_gt, fl_gt = pa_fit(Gt), fl_wmed(Gt)
            # angle oracle: predicted set, GT angle where matched
            P2 = P.copy()
            for i, j in m.items():
                P2[j, 2] = Gt[i, 2]
                # recompute PA relative to aponeurosis from the GT segment angle
                cx, cy = P[j, 0], P[j, 1]
                P2[j, 5] = abs(((Gt[i, 2] - G._slope_deg(deep["fit"]["c"], np.clip(cx, deep["lo"], deep["hi"]))) + 90) % 180 - 90)
            # selection oracle: GT segments that were detected
            keep = [i for i in m]
            G2 = Gt[keep] if keep else np.zeros((0, 7))
            recs.append(dict(image_id=name, model=model, n_gt=len(Gt), n_pred=len(P),
                             n_match=matched,
                             det=(matched / len(Gt)) if len(Gt) else np.nan,
                             extra=max(len(P) - matched, 0),
                             ang_mae=float(np.mean(ang_err)) if ang_err else np.nan,
                             pa_pred=pa_pred, pa_gt=pa_gt, pa_angle=pa_fit(P2),
                             pa_sel=pa_fit(G2), fl_pred=fl_pred, fl_gt=fl_gt,
                             fl_angle=fl_wmed(P2), fl_sel=fl_wmed(G2)))
        if k % 50 == 0:
            print(k, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(HERE / "val_segment_gap.csv", index=False)
    print("wrote", df.shape)
    print("\nsegment statistics:")
    print(df.groupby("model")[["n_gt", "n_pred", "n_match", "det", "extra", "ang_mae"]].mean().round(3).to_string())
    print("\nPA MAE (deg) under segment sets:")
    for model, g in df.groupby("model"):
        print(f"  {model:9s} pred {(g.pa_pred-g.pa_gt).abs().mean():.3f}  "
              f"angle-oracle {(g.pa_angle-g.pa_gt).abs().mean():.3f}  "
              f"selection-oracle {(g.pa_sel-g.pa_gt).abs().mean():.3f}")
    print("\nFL MAE (mm) under segment sets:")
    for model, g in df.groupby("model"):
        print(f"  {model:9s} pred {(g.fl_pred-g.fl_gt).abs().mean():.2f}  "
              f"angle-oracle {(g.fl_angle-g.fl_gt).abs().mean():.2f}  "
              f"selection-oracle {(g.fl_sel-g.fl_gt).abs().mean():.2f}")


if __name__ == "__main__":
    main()
