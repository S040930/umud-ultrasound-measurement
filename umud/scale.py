"""Per-image physical scale (pixels per mm along x and y) for the UMUD test images.

The test frames are screenshots from three devices, most resized non-uniformly to 1200x800,
so x and y need separate scales:

| layout   | sy (px/mm vertical)                        | sx (px/mm horizontal)                  |
|----------|--------------------------------------------|----------------------------------------|
| siemens  | depth-ruler span / OCR depth label          | sy * 1.125 (1152x864 -> 1200x800)      |
| telemed  | left ruler, 10 mm per tick                  | bottom ruler, 10 mm per tick           |
| crop     | = sx                                       | bottom ruler, 10 mm per tick           |
| lumify   | depth-ruler span / OCR depth label          | sy * width/height of the round P icon  |

Missing OCR values are borrowed from frames with an identical ruler, and outliers are snapped to
group medians (same device + depth). Results are cached to cache/scale_test.csv.
"""
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("UMUD_CACHE", ROOT / "cache"))
TEST_DIR = Path(os.environ.get("UMUD_TEST_DIR", ROOT / "umud-dataset/test_images_v2/test_set_v2"))
SIEMENS_ASPECT = (1200 / 1152) / (800 / 864)
_ocr = None


def ocr_text(img, scale=3):
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr(big)
    return " ".join(r[1] for r in (res or []))


def parse_depth_mm(text):
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(cm|mm)", text)
    if not m:
        return np.nan
    v = float(m.group(1).replace(",", "."))
    return v * 10 if m.group(2) == "cm" else v


def tick_positions(profile, min_gap=12, max_width=6):
    """Centres of thin bright peaks in a 1-D intensity profile."""
    p = profile.astype(np.float32)
    on = p > max(p.max() * 0.5, 40)
    pos, i = [], 0
    while i < len(p):
        if on[i]:
            j = i
            while j < len(p) and on[j]:
                j += 1
            if j - i <= max_width:
                pos.append((i + j - 1) / 2)
            i = j
        else:
            i += 1
    keep = []
    for q in pos:
        if not keep or q - keep[-1] >= min_gap:
            keep.append(q)
    return np.array(keep)


def regular_train(pos, tol=0.06, max_skip=3):
    """Longest evenly spaced run of ticks (missed ticks allowed) -> (spacing, n_intervals, first, last)."""
    best, key = (np.nan, 0, np.nan, np.nan), (0, 0)
    if len(pos) < 3:
        return best
    for i in range(len(pos) - 1):
        s = pos[i + 1] - pos[i]
        for k in range(1, max_skip + 1):
            sk = s / k
            steps, last, hits = k, pos[i + 1], 2
            for q in pos[i + 2:]:
                m = round((q - last) / sk)
                if 1 <= m <= max_skip and abs(q - last - m * sk) < tol * sk * m:
                    steps += m
                    last = q
                    hits += 1
                elif q - last > max_skip * sk * 1.5:
                    break
            if hits >= 3 and hits >= 0.6 * (steps + 1) and (steps, hits) > key:
                best, key = ((last - pos[i]) / steps, steps, pos[i], last), (steps, hits)
    return best


def best_ruler(gray, axis, band, span):
    """Scan the rows/columns in `band` for the longest regular tick train within `span`."""
    best = (np.nan, 0, np.nan, np.nan)
    lo, hi = span
    for k in range(*band):
        prof = gray[lo:hi, k] if axis == "y" else gray[k, lo:hi]
        t = regular_train(tick_positions(prof))
        if t[1] > best[1]:
            best = (t[0], t[1], t[2] + lo, t[3] + lo)
    return best


def layout(path, gray):
    h, w = gray.shape
    if path.suffix == ".png":
        return "lumify"
    if (w, h) in ((1088, 644), (1200, 800)):
        side = np.median(gray[100:h - 20, 90:140])  # Telemed screenshots have mid-grey side bars
        return "telemed" if 35 < side < 80 else "siemens"
    return "crop"


def lumify_icon_ratio(gray):
    """Width/height of the round 'P' icon, which the non-uniform resize turned into an ellipse."""
    colmean = gray[150:600].astype(float).mean(0)
    x0 = int(np.argmax(colmean[200:700] > 25)) + 200
    roi = gray[60:250, max(x0 - 90, 0):x0 - 3]
    n, lab, st, _ = cv2.connectedComponentsWithStats((roi > 20).astype(np.uint8))
    if n < 2:
        return np.nan
    i = 1 + np.argmax(st[1:, 4])
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _, (a, b), ang = cv2.fitEllipse(cs[0])
    wa, ha = (a, b) if (ang < 45 or ang > 135) else (b, a)
    return wa / ha


def measure_one(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lay = layout(path, gray)
    r = dict(image_id=path.name, layout=lay, w=w, h=h, sx=np.nan, sy=np.nan, aspect=np.nan,
             depth_mm=np.nan, tick_mm=np.nan, ny=0, nx=0, span=np.nan, ocr="", depth_src="ocr")
    if lay == "siemens":
        r["ocr"] = ocr_text(bgr[90:h - 60, 960:1100])
        _, n, a, b = best_ruler(gray, "y", (w - 80, w), (40, h - 40))
        r.update(depth_mm=parse_depth_mm(r["ocr"]), ny=n, span=b - a, aspect=SIEMENS_ASPECT)
    elif lay == "telemed":
        r["ocr"] = ocr_text(bgr[40:140, w - 110:w])
        r["depth_mm"] = parse_depth_mm(r["ocr"])
        band = (0, 20) if w == 1088 else (40, 110)
        s, n, _, _ = best_ruler(gray, "y", band, (0, h))
        r.update(sy=s / 10, ny=n, tick_mm=10.0)
        s, n, _, _ = best_ruler(gray, "x", (h - 12, h), (130, w - 130))
        r.update(sx=s / 10, nx=n)
        r["aspect"] = r["sx"] / r["sy"]
    elif lay == "crop":
        s, n, _, _ = best_ruler(gray, "x", (h - 8, h), (0, w))
        r.update(sx=s / 10, sy=s / 10, nx=n, tick_mm=10.0, aspect=1.0)
    else:  # lumify
        r["ocr"] = ocr_text(bgr[60:600, w - 120:w])
        _, n, a, b = best_ruler(gray, "y", (0, 30), (90, h - 40))
        r.update(depth_mm=parse_depth_mm(r["ocr"]), ny=n, span=b - a, aspect=lumify_icon_ratio(gray))
    return r


def _fill_depth_rulers(df):
    for lay in ("siemens", "lumify"):
        m = df.layout == lay
        key = lambda g: list(zip(g.ny, (g.span / 4).round()))
        ok = m & df.depth_mm.notna()
        lut = {}
        for k, d in zip(key(df[ok]), df.depth_mm[ok]):
            lut.setdefault(k, []).append(d)
        miss = m & df.depth_mm.isna()
        for i, k in zip(df.index[miss], key(df[miss])):
            vals = lut.get(k, [])
            if vals and len(set(vals)) == 1:
                df.loc[i, ["depth_mm", "depth_src"]] = vals[0], "lut"
        df.loc[m, "sy"] = df.span[m] / df.depth_mm[m]
        df.loc[m, "sx"] = df.sy[m] * df.aspect[m]
        df.loc[m, "tick_mm"] = df.depth_mm[m] / df.ny[m]
    return df


def _fill_crops(df, tol=0.05):
    crop = df.layout == "crop"
    grp = (df.h / 10).round()
    med = df[crop].groupby(grp[crop]).sx.median()
    for i in df.index[crop]:
        m = med[grp[i]]
        if not abs(df.sx[i] / m - 1) < tol:
            df.loc[i, ["sx", "sy"]] = m
    return df


def _snap_odd_ticks(df, ok_ticks=(2.0, 2.5, 5.0, 10.0)):
    std = df.tick_mm.round(2).isin(ok_ticks)
    med = df[std].groupby(["layout", "depth_mm"])[["sx", "sy"]].median()
    for i in df.index[~std & df.depth_mm.notna()]:
        k = (df.layout[i], df.depth_mm[i])
        if k in med.index:
            df.loc[i, ["sx", "sy"]] = med.loc[k].values
    return df


def _snap_device_aspect(df, tol=0.03):
    tm = df.layout == "telemed"
    med = df[tm].groupby(["w", "h"]).aspect.median()
    for i in df.index[tm]:
        m = med[(df.w[i], df.h[i])]
        if not abs(df.aspect[i] / m - 1) < tol:
            df.loc[i, "sx"] = df.sy[i] * m
            df.loc[i, "aspect"] = m
    return df


def test_scales(files, refresh=False):
    out = CACHE / "scale_test.csv"
    if out.exists() and not refresh:
        return pd.read_csv(out)
    df = pd.DataFrame([measure_one(Path(p)) for p in files])
    df = _snap_device_aspect(_snap_odd_ticks(_fill_crops(_fill_depth_rulers(df))))
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    files = sorted(TEST_DIR.glob("IMG_*"))
    df = test_scales(files, refresh=True)
    print(df.groupby("layout").agg(n=("sx", "size"), sx=("sx", "median"), sy=("sy", "median"),
                                   aspect=("aspect", "median"), missing=("sx", lambda s: s.isna().sum())).round(3))
    print("depth source:", df.depth_src.value_counts().to_dict())