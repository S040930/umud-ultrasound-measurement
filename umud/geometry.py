"""PA / FL / MT from aponeurosis and fascicle probability maps, in millimetres.

Host protocol (forum answers by the organizers):
* MT: three *vertical* image lines (left / middle / right) between the aponeuroses, averaged.
* PA: angle between fascicle and the slope of the *deep* aponeurosis, at fascicle insertions.
* FL: three fascicles chosen to minimise extrapolation, extended linearly to both aponeuroses.

All coordinates are physical: X = x * mx, Y = y * my (mm per probability-map pixel), so
non-square pixels are handled. Every choice that is not fixed by the protocol is a key in
`DEFAULT`, so variants can be compared on the expert-labelled OSF benchmark.
"""
import cv2
import numpy as np

DEFAULT = dict(
    apo_thr=0.5,
    mt_mode="inner_vertical",   
    mt_xs=(0.2, 0.5, 0.8),      
    pa_mode="depth_fit",        
    pa_at=0.9,                  
    fl_mode="extend_inner",     
    fl_select="weighted",       
    fl_factor=1.0,
)
FALLBACK = dict(pa_deg=15.0, fl_mm=70.0, mt_mm=20.0)


def _column_profile(mask_comp, prob, cols):
    """Per column of one component: weighted centre, top edge and bottom edge (map pixels)."""
    ys, xs = np.nonzero(mask_comp)
    cy, top, bot = [], [], []
    for c in cols:
        yc = ys[xs == c]
        cy.append(np.average(yc, weights=prob[yc, c]))
        top.append(yc.min() - 0.5)
        bot.append(yc.max() + 0.5)
    return np.array(cy), np.array(top), np.array(bot)


def aponeuroses(p_apo, mx, my, thr=0.5, merge_mm=4.0, min_gap_mm=6.0, min_rel_extent=0.35):
    """Superficial and deep aponeurosis as dicts of quadratic fits (Y in mm as a function of X in mm).

    Each band has fits for its centreline ("c"), upper edge ("top") and lower edge ("bot").
    Components less than `merge_mm` apart in depth are merged (fragmented / double lines).
    """
    h, w = p_apo.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_apo > thr).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, 2] < 0.03 * w:
            continue
        m = lab == i
        cols = np.unique(np.nonzero(m)[1])
        cy, top, bot = _column_profile(m, p_apo, cols)
        comps.append(dict(X=cols * mx, c=cy * my, top=top * my, bot=bot * my))
    if not comps:
        return None
    xc = np.median(np.concatenate([c["X"] for c in comps]))
    depth = [np.polyval(np.polyfit(c["X"], c["c"], 1), xc) if len(c["X"]) > 1 else c["c"].mean() for c in comps]
    bands = []
    for k in np.argsort(depth):
        if bands and depth[k] - bands[-1]["d"] < merge_mm:
            b = bands[-1]
            for key in ("X", "c", "top", "bot"):
                b[key] = np.concatenate([b[key], comps[k][key]])
        else:
            bands.append(dict(d=depth[k], **comps[k]))
    ext = np.array([b["X"].max() - b["X"].min() for b in bands])
    bands = [b for b, e in zip(bands, ext) if e >= min_rel_extent * ext.max()]
    out = []
    for b in bands:
        if out and b["d"] - out[-1]["d"] < min_gap_mm:
            continue
        deg = 2 if b["X"].max() - b["X"].min() > 15 else 1
        b["fit"] = {k: np.polyfit(b["X"], b[k], deg) for k in ("c", "top", "bot")}
        b["lo"], b["hi"] = b["X"].min(), b["X"].max()
        out.append(b)
        if len(out) == 2:
            break
    return out if len(out) == 2 else None


def _shared_span(sup, deep):
    lo, hi = max(sup["lo"], deep["lo"]), min(sup["hi"], deep["hi"])
    if hi - lo < 3:
        lo, hi = min(sup["lo"], deep["lo"]), max(sup["hi"], deep["hi"])
    return lo, hi


def muscle_thickness(sup, deep, mode, xs_rel):
    lo, hi = _shared_span(sup, deep)
    X = lo + np.array(xs_rel) * (hi - lo)
    if mode == "inner_vertical":
        d = np.polyval(deep["fit"]["top"], X) - np.polyval(sup["fit"]["bot"], X)
    elif mode == "centre_vertical":
        d = np.polyval(deep["fit"]["c"], X) - np.polyval(sup["fit"]["c"], X)
    elif mode == "centre_minus_half":
        th = lambda b: np.median(b["bot"] - b["top"])
        d = np.polyval(deep["fit"]["c"], X) - np.polyval(sup["fit"]["c"], X) - (th(sup) + th(deep)) / 2
    else:
        raise ValueError(mode)
    return float(np.mean(d))


def fascicle_segments(p_fasc, mx, my, thr=0.5, min_len_mm=4.0):
    """Long, thin connected components -> (cx, cy, angle_deg, length_mm) in physical units."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_fasc > thr).astype(np.uint8), connectivity=8)
    segs = []
    for i in range(1, n):
        if st[i, 4] < 6:
            continue
        ys, xs = np.nonzero(lab == i)
        P = np.stack([xs * mx, ys * my], 1)
        c = P.mean(0)
        _, s, vt = np.linalg.svd(P - c, full_matrices=False)
        proj = (P - c) @ vt[0]
        L = proj.max() - proj.min()
        if L < min_len_mm or s[0] < 3 * (s[1] + 1e-6):
            continue
        ang = (np.degrees(np.arctan2(vt[0][1], vt[0][0])) + 90) % 180 - 90
        segs.append((c[0], c[1], ang, L))
    return segs


def _slope_deg(poly, X):
    return float(np.degrees(np.arctan(np.polyval(np.polyder(poly), X))))


def _intersect(cx, cy, ang, poly):
    """Intersection of the line through (cx, cy) at `ang` with the polynomial curve nearest to cx."""
    k = np.tan(np.radians(ang))
    q = np.array(poly, dtype=float).copy()
    q[-1] -= cy - k * cx
    q[-2] -= k
    r = np.roots(q)
    r = r[np.isreal(r)].real
    if len(r) == 0:
        return None
    X = r[np.argmin(np.abs(r - cx))]
    return np.array([X, cy + k * (X - cx)])


def _wmedian(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


def measure(p_apo, p_fasc, mx, my, **kw):
    """Measure one image. Returns dict with pa_deg, fl_mm, mt_mm, ok and per-segment data."""
    P = {**DEFAULT, **kw}
    out = dict(FALLBACK, ok=False, segs=np.zeros((0, 4)))
    apo = aponeuroses(p_apo, mx, my, thr=P["apo_thr"])
    if apo is None:
        return out
    sup, deep = apo
    out["apo"] = apo
    out["mt_mm"] = muscle_thickness(sup, deep, P["mt_mode"], P["mt_xs"])
    inner = P["fl_mode"] != "extend_centre"
    sup_line = sup["fit"]["bot"] if inner else sup["fit"]["c"]
    deep_line = deep["fit"]["top"] if inner else deep["fit"]["c"]

    rows = []  
    for cx, cy, ang, L in fascicle_segments(p_fasc, mx, my):
        ys, yd = np.polyval(sup["fit"]["c"], cx), np.polyval(deep["fit"]["c"], cx)
        if not (ys - 2 < cy < yd + 2):
            continue
        pa = abs(((ang - _slope_deg(deep["fit"]["c"], np.clip(cx, deep["lo"], deep["hi"]))) + 90) % 180 - 90)
        if not (2 < pa < 60):
            continue
        p1, p2 = _intersect(cx, cy, ang, sup_line), _intersect(cx, cy, ang, deep_line)
        fl = np.linalg.norm(p1 - p2) if p1 is not None and p2 is not None else np.nan
        rows.append(((cy - ys) / max(yd - ys, 1e-6), pa, L, fl))
    if not rows:
        return out
    S = np.array(rows)
    out["segs"] = S
    out["ok"] = True

    pa = None
    if P["pa_mode"] == "depth_fit":
        pa = pa_depth_fit(S, P["pa_at"])
    elif P["pa_mode"] == "deep_half":
        deep_rows = S[S[:, 0] > 0.5]
        if len(deep_rows) >= 2:
            pa = _wmedian(deep_rows[:, 1], deep_rows[:, 2])
    out["pa_deg"] = pa if pa is not None else _wmedian(S[:, 1], S[:, 2])

    fl_sin = out["mt_mm"] / np.sin(np.radians(max(out["pa_deg"], 3.0)))
    good = np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300)
    if not good.any():
        fl_ext = fl_sin
    elif P["fl_select"] == "top3":
        g = S[good]
        fl_ext = float(np.mean(g[np.argsort(-g[:, 2])[:3], 3]))
    elif P["fl_select"] == "visible":
        fl_ext = _wmedian(S[good, 3], S[good, 2] ** 2 / S[good, 3])
    else:
        fl_ext = _wmedian(S[good, 3], S[good, 2])
    if P["fl_mode"] == "mt_over_sin":
        fl = fl_sin
    elif P["fl_mode"] == "avg":
        fl = 0.5 * (fl_ext + fl_sin)
    else:
        fl = fl_ext
    out["fl_mm"] = fl * P["fl_factor"]
    return out


def pa_depth_fit(S, at, min_n=5):
    """PA as a weighted linear function of relative depth, evaluated near the deep insertion."""
    if len(S) < min_n or np.ptp(S[:, 0]) < 0.2:
        return None
    return float(np.polyval(np.polyfit(S[:, 0], S[:, 1], 1, w=np.sqrt(S[:, 2])), at))


# Fixed engineering hypotheses for the complete candidate; never tuned at runtime.
ROBUST_V1 = dict(short_min_mm=1.5, long_min_mm=4., short_radius_deg=7.5,
                 short_min_count=3, short_min_support_mm=6., short_min_fraction=.6,
                 short_max_mad_deg=3., fit_min_count=5, fit_min_span=.2,
                 fit_max_extrapolation=.15, fit_max_rms_deg=3., pa_at=.9, fl_factor=.9)


def _supported_pa(S):
    info = dict(reject_reason=None, depth_min=None, depth_max=None,
                extrapolation=None, residual_rms=None)
    if not len(S):
        info['reject_reason'] = 'no_long_segments'
        return None, info
    x, y, w = S[:, 0], S[:, 1], S[:, 2]
    lo, hi = float(x.min()), float(x.max())
    extra = max(lo - .9, .9 - hi, 0.)
    info.update(depth_min=lo, depth_max=hi, extrapolation=extra)
    if len(S) < 5: info['reject_reason'] = 'min_segments'
    elif hi - lo < .2 - 1e-12: info['reject_reason'] = 'depth_span'
    elif extra > .15 + 1e-12: info['reject_reason'] = 'extrapolation'
    else:
        fit = np.polyfit(x, y, 1, w=np.sqrt(w))
        value = float(np.polyval(fit, .9))
        rms = float(np.sqrt(np.sum(w * (np.polyval(fit, x) - y) ** 2) / w.sum()))
        info['residual_rms'] = rms if np.isfinite(rms) else None
        if not np.isfinite(value) or not np.isfinite(rms): info['reject_reason'] = 'nonfinite'
        elif rms > 3.: info['reject_reason'] = 'residual'
        elif not 2 + 1e-12 < value < 60 - 1e-12: info['reject_reason'] = 'angle_range'
        else: return value, info
    return None, info


def _short_direction(S):
    info = dict(count=len(S), inlier_count=0, support_mm=0., fraction=0., mad_deg=None,
                reject_reasons=[], median_pa=None)
    if not len(S):
        info['reject_reasons'] = ['no_short_segments']
        return None, info
    # S columns: relative depth, local PA, visible length. Stable tie breaking.
    choices = []
    for angle in S[:, 1]:
        indices = np.flatnonzero(np.abs(S[:, 1] - angle) <= 7.5 + 1e-12)
        choices.append((float(S[indices, 2].sum()), len(indices), -float(angle), indices))
    support, count, _, indices = max(choices, key=lambda item: item[:3])
    y, w = S[indices, 1], S[indices, 2]
    median = _wmedian(y, w)
    mad = _wmedian(np.abs(y - median), w)
    fraction = support / float(S[:, 2].sum())
    reasons = []
    if count < 3: reasons.append('min_count')
    if support < 6. - 1e-12: reasons.append('support_length')
    if fraction < .6 - 1e-12: reasons.append('support_fraction')
    if mad > 3.: reasons.append('angle_mad')
    info.update(inlier_count=count, support_mm=support, fraction=fraction,
                mad_deg=mad, median_pa=median, reject_reasons=reasons)
    return (None if reasons else median), info


def measure_robust(p_apo, p_fasc, mx, my):
    """Complete robust_v1 candidate; legacy measure() remains unchanged.

    Long-segment table keeps the legacy four columns; invalid intersections are
    NaN internally, counted in quality, and must serialize as null in reports.
    """
    for probability in (p_apo, p_fasc):
        if probability.ndim != 2 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError('Expected finite 2D probabilities in [0,1]')
    if p_apo.shape != p_fasc.shape or not np.isfinite([mx, my]).all() or mx <= 0 or my <= 0:
        raise ValueError('Expected matching grids and positive finite physical pixel sizes')
    quality = dict(policy='robust_v1', pa_source='constant', fl_source='constant',
                   reason=None, long_count=0, short_count=0, invalid_intersections=0,
                   pa_fit=None, short_support=None)
    out = dict(FALLBACK, ok=False, segs=np.zeros((0, 4)), apo=None, quality=quality)
    bands = aponeuroses(p_apo, mx, my, thr=.5)
    if bands is None:
        quality['reason'] = 'no_apo'
        return out
    sup, deep = bands
    out['apo'] = bands
    out['mt_mm'] = muscle_thickness(sup, deep, 'inner_vertical', (.2, .5, .8))
    longs, shorts = [], []
    # One connected-component/SVD pass, then partition by length.
    for cx, cy, angle, length in fascicle_segments(p_fasc, mx, my, thr=.5, min_len_mm=1.5):
        ys, yd = np.polyval(sup['fit']['c'], cx), np.polyval(deep['fit']['c'], cx)
        if not ys - 2 < cy < yd + 2: continue
        pa = abs((angle - _slope_deg(deep['fit']['c'], np.clip(cx, deep['lo'], deep['hi'])) + 90) % 180 - 90)
        if not 2 < pa < 60: continue
        depth = (cy - ys) / max(yd - ys, 1e-6)
        if length < 4.:
            shorts.append((depth, pa, length))
            continue
        p1 = _intersect(cx, cy, angle, sup['fit']['c'])
        p2 = _intersect(cx, cy, angle, deep['fit']['c'])
        fl = np.linalg.norm(p1 - p2) if p1 is not None and p2 is not None else np.nan
        longs.append((depth, pa, length, fl))
    S = np.asarray(longs, dtype=float).reshape(-1, 4)
    T = np.asarray(shorts, dtype=float).reshape(-1, 3)
    out['segs'] = S
    quality.update(long_count=len(S), short_count=len(T))
    direction = None
    if len(S):
        direction = _wmedian(S[:, 1], S[:, 2])
        fit, quality['pa_fit'] = _supported_pa(S)
        out['pa_deg'] = direction if fit is None else fit
        quality['pa_source'] = 'long_median' if fit is None else 'depth_fit'
    else:
        direction, quality['short_support'] = _short_direction(T)
        if direction is not None:
            out['pa_deg'] = direction
            quality['pa_source'] = 'short_consensus'
    out['ok'] = direction is not None
    if direction is None:
        quality['reason'] = 'no_reliable_direction'
        return out
    good = np.isfinite(S[:, 3]) & (S[:, 3] > 10) & (S[:, 3] < 300)
    quality['invalid_intersections'] = int(len(S) - good.sum())
    if good.any():
        out['fl_mm'] = _wmedian(S[good, 3], S[good, 2]) * .9
        quality['fl_source'] = 'intersection'
        return out
    mt = out['mt_mm']
    if not np.isfinite(mt) or mt <= 0:
        quality['reason'] = 'invalid_mt'
        return out
    raw_fl = mt / np.sin(np.radians(max(direction, 3.)))
    if not np.isfinite(raw_fl) or not 10 < raw_fl < 300:
        quality['reason'] = 'invalid_sine_length'
        return out
    out['fl_mm'] = float(raw_fl * .9)
    quality['fl_source'] = 'long_median_sine' if len(S) else 'short_median_sine'
    return out
