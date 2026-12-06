"""Run the measurement and scoring code without the dataset or checkpoints.

    python examples/synthetic_demo.py

It builds two synthetic aponeurosis bands and one fascicle, measures MT/PA/FL,
then scores a toy prediction CSV with the official metric.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from umud import fusion, geometry, metrics  # noqa: E402


def make_image(size=400, top=80, bottom=300):
    p_apo = np.zeros((size, size), np.float32)
    p_apo[top:top + 6, 20:size - 20] = 1.0
    p_apo[bottom:bottom + 6, 20:size - 20] = 1.0
    p_fasc = np.zeros((size, size), np.float32)
    for t in np.linspace(0, 1, 800):
        x = int(round(100 + 200 * t))
        y = int(round(100 + 100 * t))
        p_fasc[y - 1:y + 2, x - 1:x + 2] = 1.0
    return p_apo, p_fasc


def main() -> None:
    p_apo, p_fasc = make_image()
    out = geometry.measure(p_apo, p_fasc, mx=0.09, my=0.09)
    print("synthetic image (0.09 mm/px)")
    print(f"  ok={out['ok']}  MT={out['mt_mm']:.2f} mm  "
          f"PA={out['pa_deg']:.2f}°  FL={out['fl_mm']:.2f} mm")
    print(f"  segments: {len(out['segs'])}")

    gt = pd.DataFrame({"image_id": ["a", "b"], "pa_deg": [15.0, 20.0],
                       "fl_mm": [80.0, 90.0], "mt_mm": [20.0, 22.0]})
    pred = gt.copy()
    pred[["pa_deg", "fl_mm", "mt_mm"]] += [1.0, 2.0, 0.3]
    res = metrics.score_frame(pred.set_index("image_id"), gt.set_index("image_id"))
    print("\nofficial score on a toy pair:")
    print(f"  MAE PA={res['mae_pa_deg']:.2f}°  FL={res['mae_fl_mm']:.2f} mm  "
          f"MT={res['mae_mt_mm']:.2f} mm")
    print(f"  score = mean(MAE/tau) = {res['score']:.5f}")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gt.to_csv(d / "gt.csv", index=False)
        pred.to_csv(d / "pred.csv", index=False)
        print("\n  umud-score on the same pair:")
        print("  ", end="")
        res2 = metrics.score(d / "pred.csv", d / "gt.csv")
        print(f"score={res2['score']:.5f}")

    fused = fusion.fuse([(pred, 0.75), (gt, 0.25)])
    print("\n  75/25 measurement fusion (first row):")
    print("  ", fused.iloc[0][["pa_deg", "fl_mm", "mt_mm"]].to_dict())


if __name__ == "__main__":
    main()
