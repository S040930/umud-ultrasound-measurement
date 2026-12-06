"""Average PA/FL/MT measurements from two submission CSVs.

The reference notebook's public-LB notes say probability-map averaging destroys
the 1-pixel fascicle lines, so fusion happens at the measurement level.
"""
import argparse

import numpy as np
import pandas as pd

RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--w-b", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a = pd.read_csv(args.a).set_index("image_id").sort_index()
    b = pd.read_csv(args.b).set_index("image_id").sort_index()
    assert a.index.equals(b.index), "image_id sets differ"
    df = a.copy()
    for c in RANGES:
        df[c] = (1 - args.w_b) * a[c] + args.w_b * b[c]
        df[c] = df[c].clip(*RANGES[c])
    df = df.reset_index()
    assert len(df) == len(a) and np.isfinite(df[list(RANGES)].to_numpy()).all()
    df.round(3).to_csv(args.out, index=False)
    print(df[list(RANGES)].describe().round(2).to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
