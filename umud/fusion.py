"""Weighted measurement-level fusion of submission CSVs.

The competition is scored on PA/FL/MT, so fusion happens on the three
measurements, never on probability maps: averaging thin fascicle maps blurs the
1-pixel lines and the aponeurosis band thickness that the geometry relies on.

    python -m umud.fusion --out fused.csv v5.csv:0.4 ref.csv:0.4 v4.csv:0.2

Weights are normalised to sum to one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def _as_frame(item) -> pd.DataFrame:
    """Accept a CSV path, a DataFrame, or a Series with an image_id column."""
    if isinstance(item, (str, Path)):
        d = pd.read_csv(item)
    elif isinstance(item, pd.Series):
        d = item.to_frame().T
    else:
        d = item.copy()
    if "image_id" in d.columns:
        d = d.set_index("image_id")
    d = d.sort_index()
    if d.index.has_duplicates:
        raise ValueError("duplicate image_id")
    return d


def fuse(paths_weights: list[tuple]) -> pd.DataFrame:
    parts, weights = [], []
    for item, weight in paths_weights:
        d = _as_frame(item)
        parts.append(d)
        weights.append(float(weight))
    w = np.asarray(weights, dtype=float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    w = w / w.sum()
    idx = parts[0].index
    for d in parts[1:]:
        if not d.index.equals(idx):
            raise ValueError("image_id sets differ")
    out = pd.DataFrame(index=idx)
    for c in RANGES:
        out[c] = sum(wi * d[c] for wi, d in zip(w, parts))
        out[c] = out[c].clip(*RANGES[c])
    out = out.reset_index()
    if len(out) != len(idx) or not np.isfinite(out[list(RANGES)].to_numpy()).all():
        raise ValueError("invalid fused values")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("pairs", nargs="+", help="csv:weight")
    args = ap.parse_args()
    pairs = []
    for item in args.pairs:
        path, weight = item.rsplit(":", 1)
        pairs.append((path, float(weight)))
    df = fuse(pairs)
    df.round(3).to_csv(args.out, index=False)
    print(df[list(RANGES)].describe().round(2).to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
