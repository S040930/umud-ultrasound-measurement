import numpy as np
import pytest

from umud import geometry


def synthetic_maps(size=400, top=80, bottom=300, line=((100, 100), (300, 200))):
    """Two horizontal aponeurosis bands and one straight fascicle crossing them."""
    h = w = size
    p_apo = np.zeros((h, w), np.float32)
    p_apo[top:top + 6, 20:w - 20] = 1.0
    p_apo[bottom:bottom + 6, 20:w - 20] = 1.0
    p_fasc = np.zeros((h, w), np.float32)
    x0, y0 = line[0]
    x1, y1 = line[1]
    for t in np.linspace(0, 1, 800):
        x = int(round(x0 + t * (x1 - x0)))
        y = int(round(y0 + t * (y1 - y0)))
        p_fasc[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = 1.0
    return p_apo, p_fasc


def test_measure_recovers_synthetic_geometry():
    p_apo, p_fasc = synthetic_maps()
    out = geometry.measure(p_apo, p_fasc, 0.09, 0.09)
    assert out["ok"]
    # inner-to-inner: (300 - 84) px * 0.09 mm/px ~= 19.4 mm
    assert 18.0 < out["mt_mm"] < 21.0
    # line rises 100 px over 200 px -> 26.6 deg from horizontal
    assert 24.0 < out["pa_deg"] < 30.0
    # (300 - 80) px / sin(26.6) * 0.09 ~= 43 mm
    assert 38.0 < out["fl_mm"] < 49.0
    assert len(out["segs"]) == 1


def test_centerline_extension_changes_fl():
    p_apo, p_fasc = synthetic_maps()
    inner = geometry.measure(p_apo, p_fasc, 0.09, 0.09, fl_mode="extend_inner")
    centre_raw = geometry.measure(p_apo, p_fasc, 0.09, 0.09, fl_mode="extend_centre")
    centre = geometry.measure(p_apo, p_fasc, 0.09, 0.09,
                              fl_mode="extend_centre", fl_factor=0.9)
    # centre-to-centre spans more than inner-to-inner
    assert centre_raw["fl_mm"] > inner["fl_mm"]
    # the deployed x0.9 correction brings it back below the inner-edge length
    assert centre["fl_mm"] < inner["fl_mm"]
    assert centre["fl_mm"] == pytest.approx(centre_raw["fl_mm"] * 0.9)


def test_empty_fascicle_map_returns_fallback():
    p_apo, _ = synthetic_maps()
    out = geometry.measure(p_apo, np.zeros_like(p_apo), 0.09, 0.09)
    assert not out["ok"]
    assert out["pa_deg"] == geometry.FALLBACK["pa_deg"]
    assert out["fl_mm"] == geometry.FALLBACK["fl_mm"]


def test_robust_measure_runs_and_reports_quality():
    p_apo, p_fasc = synthetic_maps()
    out = geometry.measure_robust(p_apo, p_fasc, 0.09, 0.09)
    assert out["quality"]["policy"] == "robust_v1"
    assert out["quality"]["long_count"] == 1
    assert out["mt_mm"] > 0


def test_wmedian_respects_weights():
    v = np.array([1.0, 2.0, 3.0])
    w = np.array([1.0, 1.0, 10.0])
    assert geometry._wmedian(v, w) == 3.0
