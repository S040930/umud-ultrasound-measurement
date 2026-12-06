"""The official UMUD score and measurement-level error summaries.

The competition scores physical measurement error, not segmentation overlap::

    score = mean(MAE_target / tau_target),  tau = (PA 6 deg, FL 12 mm, MT 3 mm)

Lower is better.  The per-unit cost is therefore 1/18 per degree of PA, 1/36
per mm of FL and 1/9 per mm of MT — one millimetre of thickness error costs
four times one millimetre of fascicle-length error.

``score_frame`` accepts two DataFrames with columns
``image_id, pa_deg, fl_mm, mt_mm``.  The CLI also reports a paired bootstrap
confidence interval for the score difference between two submissions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TAU = {"pa_deg": 6.0, "fl_mm": 12.0, "mt_mm": 3.0}
COLUMNS = ["pa_deg", "fl_mm", "mt_mm"]


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"image_id", *COLUMNS} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.image_id.duplicated().any():
        raise ValueError(f"{path}: duplicate image_id")
    return df.set_index("image_id").sort_index()


def per_target_mae(pred: pd.DataFrame, gt: pd.DataFrame) -> dict[str, float]:
    """Mean absolute error per target; both frames must share the same index."""
    if not pred.index.equals(gt.index):
        raise ValueError("image_id sets differ")
    return {c: float((pred[c] - gt[c]).abs().mean()) for c in COLUMNS}


def score_frame(pred: pd.DataFrame, gt: pd.DataFrame) -> dict[str, float]:
    """Return the official score and its three weighted components."""
    mae = per_target_mae(pred, gt)
    parts = {c: mae[c] / TAU[c] for c in COLUMNS}
    return {"score": float(np.mean(list(parts.values()))), **{f"mae_{c}": v for c, v in mae.items()},
            **{f"part_{c}": v for c, v in parts.items()}}


def score(path_pred: str | Path, path_gt: str | Path) -> dict[str, float]:
    return score_frame(load(path_pred), load(path_gt))


def bootstrap_delta(pred_a: pd.DataFrame, pred_b: pd.DataFrame, gt: pd.DataFrame,
                    n: int = 10_000, seed: int = 42) -> dict[str, float]:
    """Paired image bootstrap of score(A) - score(B); negative favour A."""
    if not (pred_a.index.equals(pred_b.index) and pred_a.index.equals(gt.index)):
        raise ValueError("image_id sets differ")
    rng = np.random.default_rng(seed)
    ea = (pred_a[COLUMNS] - gt[COLUMNS]).abs().to_numpy() / np.array([TAU[c] for c in COLUMNS])
    eb = (pred_b[COLUMNS] - gt[COLUMNS]).abs().to_numpy() / np.array([TAU[c] for c in COLUMNS])
    n_img = len(ea)
    delta = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, n_img, n_img)
        delta[i] = ea[idx].mean() - eb[idx].mean()
    return {"delta": float(ea.mean() - eb.mean()), "ci_low": float(np.quantile(delta, 0.025)),
            "ci_high": float(np.quantile(delta, 0.975)), "n_images": n_img, "n_boot": n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred", help="submission CSV: image_id,pa_deg,fl_mm,mt_mm")
    ap.add_argument("gt", help="ground-truth CSV with the same columns")
    ap.add_argument("--compare", help="second submission for a paired bootstrap")
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()
    pred, gt = load(args.pred), load(args.gt)
    res = score_frame(pred, gt)
    print(f"images {len(pred)}")
    for c in COLUMNS:
        print(f"  {c:6s} MAE {res[f'mae_{c}']:8.3f}  / tau {TAU[c]:g}  -> {res[f'part_{c}']:.4f}")
    print(f"  official score = mean(MAE/tau) = {res['score']:.5f}")
    if args.compare:
        other = load(args.compare)
        boot = bootstrap_delta(pred, other, gt, n=args.boot)
        print(f"  delta vs {args.compare}: {boot['delta']:+.5f} "
              f"95% CI [{boot['ci_low']:+.5f}, {boot['ci_high']:+.5f}] ({boot['n_boot']} boots)")


if __name__ == "__main__":
    main()
