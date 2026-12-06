"""Weighted measurement-level fusion of any number of submission CSVs.

    python fuse_multi.py --out fused.csv v5.csv:0.4 ref.csv:0.4 v4.csv:0.2

Weights are normalised to sum to one.  PA/FL/MT are averaged independently and
clipped to the competition ranges; probability maps are never averaged.
"""
import argparse

import numpy as np
import pandas as pd

RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("pairs", nargs="+", help="csv:weight")
    args = ap.parse_args()
    parts, weights = [], []
    for item in args.pairs:
        path, w = item.rsplit(":", 1)
        d = pd.read_csv(path).set_index("image_id").sort_index()
        parts.append(d)
        weights.append(float(w))
    w = np.array(weights)
    assert (w >= 0).all() and w.sum() > 0
    w = w / w.sum()
    idx = parts[0].index
    for d in parts[1:]:
        assert d.index.equals(idx), "image_id sets differ"
    out = pd.DataFrame(index=idx)
    for c in RANGES:
        out[c] = sum(wi * d[c] for wi, d in zip(w, parts))
        out[c] = out[c].clip(*RANGES[c])
    out = out.reset_index()
    assert len(out) == len(idx) and out.image_id.is_unique
    assert np.isfinite(out[list(RANGES)].to_numpy()).all()
    out.round(3).to_csv(args.out, index=False)
    print("weights", dict(zip([p.rsplit(':', 1)[0].split('/')[-1] for p in args.pairs], w.round(4))))
    print(out[list(RANGES)].describe().round(2).to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
