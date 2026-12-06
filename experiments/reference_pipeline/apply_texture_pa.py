"""Drop-in post-processing for a V5 run: fuse texture PA into the submission.

Run after the V5 notebook's `inference()` has written
`<run>/inference/details.csv` and `<run>/inference/probabilities/*.apo.npy`.
It uses the run's own APO probabilities (not the public APO model), so the
texture angle and the segmentation PA share one aponeurosis definition.

    python apply_texture_pa.py --run /path/to/runs/hybrid_fasc_003 \
        --scales /path/to/scales_corrected.csv \
        --test-dir /path/to/test_set_v2 \
        --w 0.25 --gate 4 --out submission_texture.csv

Only PA changes; FL and MT are copied from `details.csv` (the verified V5
values).  The validation study found w=0.25 with a peak-ratio gate near 4 to be
the best trade-off; see analysis/fasc_optimization/borrow_results.md.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import refgeom
import reftexture


def read_gray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scales", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--w", type=float, default=0.25)
    ap.add_argument("--gate", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    details = pd.read_csv(run / "inference/details.csv").set_index("image_id")
    scales = pd.read_csv(args.scales).set_index("image_id")
    test_dir = Path(args.test_dir)
    prob_dir = run / "inference/probabilities"

    rows, used, skipped = [], 0, 0
    for image_id, d in details.iterrows():
        path = test_dir / image_id
        gray = read_gray(path)
        H0, W0 = gray.shape
        pa_map = np.load(prob_dir / (image_id + ".apo.npy"), allow_pickle=False).astype(np.float32)
        h, w = pa_map.shape
        s = scales.loc[image_id]
        sx, sy = float(s.sx), float(s.sy)
        mx, my = (W0 / w) / sx, (H0 / h) / sy
        apo = refgeom.aponeuroses(pa_map, mx, my)
        pa = float(d.pa_deg)
        t = None
        if apo is not None and np.isfinite(sx) and np.isfinite(sy):
            t = reftexture.texture_angle_conf(gray, sx, sy, apo)
            if t["ok"] and np.isfinite(t["peak_ratio"]) and t["peak_ratio"] >= args.gate:
                pa = (1 - args.w) * pa + args.w * t["pa"]
                used += 1
            else:
                skipped += 1
        else:
            skipped += 1
        rows.append(dict(image_id=image_id, pa_deg=float(np.clip(pa, 5, 45)),
                         fl_mm=float(d.fl_mm), mt_mm=float(d.mt_mm),
                         tex_used=bool(apo is not None and t is not None and t.get("ok") and t.get("peak_ratio", 0) >= args.gate)))
    out = pd.DataFrame(rows)
    out[["image_id", "pa_deg", "fl_mm", "mt_mm"]].round(3).to_csv(args.out, index=False)
    print(out[["pa_deg", "fl_mm", "mt_mm"]].describe().round(2).to_string())
    print("texture fused", used, "skipped", skipped)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
