import numpy as np
import pandas as pd
import pytest

from umud import fusion, metrics


def frame(pa, fl, mt):
    return pd.DataFrame({
        "image_id": [f"img{i}" for i in range(len(pa))],
        "pa_deg": pa, "fl_mm": fl, "mt_mm": mt,
    }).set_index("image_id")


def test_official_score_is_mean_of_normalised_mae():
    gt = frame([10.0, 20.0], [80.0, 90.0], [20.0, 22.0])
    pred = frame([11.0, 21.0], [82.0, 92.0], [20.3, 22.3])
    res = metrics.score_frame(pred, gt)
    expected = (1 / 3) * (1 / 6 + 2 / 12 + 0.3 / 3)
    assert res["score"] == pytest.approx(expected)
    assert res["mae_pa_deg"] == pytest.approx(1.0)
    assert res["mae_fl_mm"] == pytest.approx(2.0)
    assert res["mae_mt_mm"] == pytest.approx(0.3)


def test_mt_costs_more_than_fl_per_mm():
    # 1 mm of MT error should cost four times 1 mm of FL error
    gt = frame([10.0], [80.0], [20.0])
    mt = frame([10.0], [80.0], [21.0])
    fl = frame([10.0], [81.0], [20.0])
    r_mt = metrics.score_frame(mt, gt)["score"]
    r_fl = metrics.score_frame(fl, gt)["score"]
    assert r_mt == pytest.approx(4 * r_fl)


def test_bootstrap_delta_prefers_better_candidate():
    rng = np.random.default_rng(0)
    gt = frame(rng.normal(15, 3, 50), rng.normal(80, 10, 50), rng.normal(20, 2, 50))
    good = gt.copy()
    bad = gt.copy()
    bad[["pa_deg", "fl_mm", "mt_mm"]] += 1.0
    boot = metrics.bootstrap_delta(good, bad, gt, n=500)
    assert boot["delta"] < 0
    assert boot["ci_high"] < 0
    assert boot["n_images"] == 50


def test_fusion_normalises_weights_and_clips():
    a = pd.DataFrame({"image_id": ["x"], "pa_deg": [10.0], "fl_mm": [80.0], "mt_mm": [20.0]})
    b = pd.DataFrame({"image_id": ["x"], "pa_deg": [20.0], "fl_mm": [100.0], "mt_mm": [30.0]})
    out = fusion.fuse([(a, 3.0), (b, 1.0)])
    assert out.loc[0, "pa_deg"] == pytest.approx(12.5)
    assert out.loc[0, "fl_mm"] == pytest.approx(85.0)
    assert out.loc[0, "mt_mm"] == pytest.approx(22.5)


def test_fusion_rejects_mismatched_ids():
    a = pd.DataFrame({"image_id": ["x"], "pa_deg": [10.0], "fl_mm": [80.0], "mt_mm": [20.0]})
    b = pd.DataFrame({"image_id": ["y"], "pa_deg": [10.0], "fl_mm": [80.0], "mt_mm": [20.0]})
    with pytest.raises(ValueError):
        fusion.fuse([(a, 0.5), (b, 0.5)])
