"""Reference geometry from the public notebook (LB 0.336 path), kept separate
from the project's own geometry.py so variants can be compared on identical maps.

The only intentional additions are explicit knobs (pa_mode, fl_mode, factors)
so the reference definitions can be reproduced exactly and ablated.
"""
import numpy as np
import cv2


def apo_curves(p_apo, mx, my, thr=0.5, min_rel_extent=0.35, merge_mm=4.0,
               min_gap_mm=6.0, deg=2):
    h, w = p_apo.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((p_apo > thr).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, 2] < 0.03 * w:
            continue
        ys, xs = np.nonzero(lab == i)
        cols = np.unique(xs)
        cy = np.array([np.average(ys[xs == c], weights=p_apo[ys[xs == c], c]) for c in cols])
        th = np.array([(xs == c).sum() for c in cols]) * my
        comps.append((cols * mx, cy * my, th))
    if not comps:
        return []
    xc = np.median(np.concatenate([c[0] for c in comps]))
    depth = [np.polyval(np.polyfit(X, Y, 1), xc) if len(X) > 1 else Y.mean()
             for X, Y, _ in comps]
    bands = []
    for k in np.argsort(depth):
        if bands and depth[k] - bands[-1][0] < merge_mm:
            b = bands[-1]
            for j in (1, 2, 3):
                b[j] = np.concatenate([b[j], comps[k][j - 1]])
        else:
            bands.append([depth[k], *comps[k]])
    ext = np.array([b[1].max() - b[1].min() for b in bands])
    bands = [b for b, e in zip(bands, ext) if e >= min_rel_extent * ext.max()]
    out = []
    for d, X, Y, T in bands:
        if out and d - out[-1][0] < min_gap_mm:
            continue
        dd = deg if (X.max() - X.min()) > 15 else 1
        out.append((d, (np.polyfit(X, Y, dd), X.min(), X.max(), float(np.median(T)))))
        if len(out) == 2:
            break
    return [o[1] for o in out]


def slope_deg(poly, X):
    return np.degrees(np.arctan(np.polyval(np.polyder(poly), X)))


def centre_distance(sup, deep, n=50):
    lo, hi = max(sup[1], deep[1]), min(sup[2], deep[2])
    if hi - lo < 3:
        lo, hi = min(sup[1], deep[1]), max(sup[2], deep[2])
    pad = 0.1 * (hi - lo)
    Xd = np.linspace(lo + pad, hi - pad, n)
    Yd = np.polyval(deep[0], Xd)
    Xs = np.linspace(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo), 400)
    Ys = np.polyval(sup[0], Xs)
    return float(np.sqrt((Xd[:, None] - Xs[None]) ** 2 + (Yd[:, None] - Ys[None]) ** 2).min(1).mean())


def fascicle_segments(p_fasc, mx, my, thr=0.5, min_len_mm=4.0):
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


def line_curve_intersection(cx, cy, ang, poly):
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


def weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])


FALLBACK = dict(pa_deg=15.0, fl_mm=70.0, mt_mm=20.0)


def measure(p_apo, p_fasc, mx, my, *, mt_mode="ref", fl_mode="extend_centre",
            fl_factor=0.9, pa_mode="depth_fit", pa_at=0.9, fl_select="weighted"):
    out = dict(FALLBACK, n_fasc=0, ok=False, segs=np.zeros((0, 3)), mt_mm=np.nan,
               pa_deg=np.nan, fl_mm=np.nan)
    curves = apo_curves(p_apo, mx, my)
    if len(curves) < 2:
        return out
    sup, deep = curves
    if mt_mode == "ref":
        out["mt_mm"] = centre_distance(sup, deep) - (sup[3] + deep[3]) / 2
    elif mt_mode == "vertical_inner":
        lo, hi = max(sup[1], deep[1]), min(sup[2], deep[2])
        if hi - lo < 3:
            lo, hi = min(sup[1], deep[1]), max(sup[2], deep[2])
        X = lo + np.array([0.2, 0.5, 0.8]) * (hi - lo)
        out["mt_mm"] = float(np.mean(np.polyval(deep[0], X) - np.polyval(sup[0], X)))
    elif mt_mode == "vertical_centre":
        lo, hi = max(sup[1], deep[1]), min(sup[2], deep[2])
        if hi - lo < 3:
            lo, hi = min(sup[1], deep[1]), max(sup[2], deep[2])
        X = lo + np.array([0.2, 0.5, 0.8]) * (hi - lo)
        out["mt_mm"] = float(np.mean(np.polyval(deep[0], X) - np.polyval(sup[0], X)))
    pas, fls, ws, dep = [], [], [], []
    for cx, cy, ang, L in fascicle_segments(p_fasc, mx, my):
        ys_sup, ys_deep = np.polyval(sup[0], cx), np.polyval(deep[0], cx)
        if not (ys_sup - 2 < cy < ys_deep + 2):
            continue
        pa = abs(((ang - slope_deg(deep[0], np.clip(cx, deep[1], deep[2]))) + 90) % 180 - 90)
        if not (2 < pa < 60):
            continue
        p1 = line_curve_intersection(cx, cy, ang, sup[0])
        p2 = line_curve_intersection(cx, cy, ang, deep[0])
        fl = np.linalg.norm(p1 - p2) if p1 is not None and p2 is not None else np.nan
        pas.append(pa)
        ws.append(L)
        dep.append((cy - ys_sup) / max(ys_deep - ys_sup, 1e-6))
        fls.append(fl)
    out["n_fasc"] = len(pas)
    out["segs"] = np.array([dep, pas, ws], dtype=float).T.reshape(-1, 3)
    if pas:
        pas, fls, ws = map(np.array, (pas, fls, ws))
        out["pa_deg"] = weighted_median(pas, ws)
        good = np.isfinite(fls) & (fls > 10) & (fls < 300)
        if good.any():
            out["fl_mm"] = weighted_median(fls[good], ws[good]) * fl_factor
        out["ok"] = True
    return out


def pa_depth_fit(segs, at=0.9, min_n=5, min_span=0.2):
    if len(segs) < min_n or np.ptp(segs[:, 0]) < min_span:
        return None
    return float(np.polyval(np.polyfit(segs[:, 0], segs[:, 1], 1, w=np.sqrt(segs[:, 2])), at))
