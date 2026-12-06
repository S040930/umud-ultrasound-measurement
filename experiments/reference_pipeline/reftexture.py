"""Reference-notebook texture PA, with confidence diagnostics added.

The angle search is copied from the public notebook (`texture.py` cell).  The
original returns only an angle, so a flat image still produces a finite answer.
This version also returns the projection-score curve summary used to gate the
texture branch: peak prominence over the median, separation from the second
local peak, and the ROI intensity variance.
"""
import cv2
import numpy as np

from refgeom import _slope_deg


def texture_angle_conf(gray, sx, sy, apo, r=4.0, depth_lo=0.45, depth_hi=0.92, margin_mm=1.0,
                       angles=np.arange(-50, 50.5, 0.5), min_abs=4.0):
    """Return a dict with angle/pa and confidence diagnostics (nan where invalid)."""
    out = dict(angle=np.nan, pa=np.nan, best=-np.inf, second=-np.inf, median=np.nan,
               peak_ratio=np.nan, peak_gap=np.nan, roi_std=np.nan, roi_n=0, ok=False)
    sup, deep = apo
    H0, W0 = gray.shape
    iso = cv2.resize(gray, (max(int(W0 * r / sx), 8), max(int(H0 * r / sy), 8)), interpolation=cv2.INTER_AREA)
    iso = iso.astype(np.float32)
    hp = iso - cv2.GaussianBlur(iso, (0, 0), 2.0 * r)
    h, w = hp.shape
    X = (np.arange(w) + 0.5) / r
    lo, hi = max(sup["lo"], deep["lo"]), min(sup["hi"], deep["hi"])
    ytop = np.polyval(sup["fit"]["bot"], X) + margin_mm
    ybot = np.polyval(deep["fit"]["top"], X) - margin_mm
    y0 = ytop + depth_lo * (ybot - ytop)
    y1 = ytop + depth_hi * (ybot - ytop)
    Y = (np.arange(h)[:, None] + 0.5) / r
    roi = (Y >= y0[None]) & (Y <= y1[None]) & (X[None] >= lo) & (X[None] <= hi) & (ybot > ytop)[None]
    out["roi_n"] = int(roi.sum())
    if roi.sum() < 400:
        return out
    yy, xx = np.nonzero(roi)
    v = hp[yy, xx]
    out["roi_std"] = float(v.std())
    v = (v - v.mean()) / (v.std() + 1e-6)

    scored = []
    for a in angles:
        if abs(a) < min_abs:
            continue
        t = np.radians(a)
        b = np.round(-xx * np.sin(t) + yy * np.cos(t)).astype(np.int64)
        b -= b.min()
        n = np.bincount(b)
        s = np.bincount(b, weights=v)
        ok = n >= 15
        if ok.sum() < 5:
            scored.append((a, np.nan))
            continue
        mu = s[ok] / n[ok]
        score = float(np.average(mu ** 2, weights=n[ok]))
        scored.append((a, score))
    arr = np.array([(a, s) for a, s in scored if np.isfinite(s)], dtype=float)
    if len(arr) < 5:
        return out
    k = int(np.argmax(arr[:, 1]))
    best_a, best = float(arr[k, 0]), float(arr[k, 1])
    rest = arr[np.abs(arr[:, 0] - best_a) > 3.0]
    second = float(rest[:, 1].max()) if len(rest) else np.nan
    med = float(np.median(arr[:, 1]))
    out.update(angle=best_a, best=best, second=second, median=med,
               peak_ratio=best / (med + 1e-9), peak_gap=best - second)
    xc = np.clip((lo + hi) / 2, deep["lo"], deep["hi"])
    out["pa"] = float(abs(((best_a - _slope_deg(deep["fit"]["c"], xc)) + 90) % 180 - 90))
    out["ok"] = True
    return out
