"""Build a submission CSV from cached segmentation maps + per-image scales.

Usage:  python -m umud.make_sub NAME [key=value ...]
e.g.    python -m umud.make_sub v1 pa_at=0.9
Writes submissions/NAME.csv and prints per-device summaries.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from umud import geometry, scale, seg, texture

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("UMUD_CACHE", ROOT / "cache"))
TEST_DIR = Path(os.environ.get("UMUD_TEST_DIR", ROOT / "umud-dataset/test_images_v2/test_set_v2"))
SUBMISSIONS = Path(os.environ.get("UMUD_SUBMISSIONS", ROOT / "submissions"))
RANGES = {"pa_deg": (5, 45), "fl_mm": (30, 200), "mt_mm": (10, 50)}


def dhash(g, n=16):
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).ravel()


def video_runs(files, max_dist=12):
    """Group near-identical frames (the 5-frame video runs) with dHash + union-find."""
    hs = np.array([dhash(seg.read_gray(f)) for f in files], dtype=np.uint8)
    parent = list(range(len(hs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(hs)):
        for j in np.nonzero((hs[i + 1:] != hs[i]).sum(1) <= max_dist)[0] + i + 1:
            parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(hs))])


def build(params, pool_runs=True, maps_tag="test"):
    params = dict(params)
    tex_w = float(params.pop("tex_w", 0.0))
    fl_sin_w = float(params.pop("fl_sin_w", 0.0))
    files = sorted(TEST_DIR.glob("IMG_*"))
    maps = seg.cached_maps(files, maps_tag)
    sc = scale.test_scales(files).set_index("image_id")
    rows, segs = [], []
    for f in files:
        pa_map, pf_map, (H0, W0) = maps[f.name]
        h, w = pa_map.shape
        sx, sy = sc.sx[f.name], sc.sy[f.name]
        m = geometry.measure(pa_map, pf_map, mx=(W0 / w) / sx, my=(H0 / h) / sy, **params)
        segs.append(m.pop("segs"))
        apo = m.pop("apo", None)
        m["pa_tex"] = np.nan
        if tex_w > 0 and apo is not None:
            m["pa_tex"] = texture.texture_angle(seg.read_gray(f), sx, sy, apo)[1]
        rows.append(dict(image_id=f.name, layout=sc.layout[f.name], **m))
    df = pd.DataFrame(rows)

    runs_file = CACHE / "video_runs.npy"
    if not runs_file.exists():
        np.save(runs_file, video_runs(files))
    df["run"] = np.load(runs_file)

    P = {**geometry.DEFAULT, **params}
    if pool_runs and P["pa_mode"] in ("depth_fit", "deep_half"):
        for _, idx in df.groupby("run").groups.items():
            S = np.concatenate([segs[i] for i in idx])
            v = None
            if P["pa_mode"] == "depth_fit" and len(S):
                v = geometry.pa_depth_fit(S, P["pa_at"])
            elif len(S):
                deep = S[S[:, 0] > 0.5]
                if len(deep) >= 2:
                    v = geometry._wmedian(deep[:, 1], deep[:, 2])
            if v is not None:
                df.loc[idx, "pa_deg"] = v
    if tex_w > 0:
        tex = df.groupby("run").pa_tex.transform("median") if pool_runs else df.pa_tex
        df["pa_deg"] = np.where(tex.notna(), (1 - tex_w) * df.pa_deg + tex_w * tex, df.pa_deg)
    if fl_sin_w > 0:
        fl_sin = df.mt_mm / np.sin(np.radians(df.pa_deg.clip(5, 45)))
        df["fl_mm"] = (1 - fl_sin_w) * df.fl_mm + fl_sin_w * fl_sin
    for c, (lo, hi) in RANGES.items():
        df[c] = df[c].clip(lo, hi)
    return df


def build_avg(params, tags):
    """Measure on each map set separately, then average the measurements.

    Averaging the probability maps instead distorts the thin fascicle lines and the aponeurosis
    band thickness the geometry relies on (public LB 0.376 vs 0.319).
    """
    runs = [build(params, maps_tag=t) for t in tags]
    df = runs[0]
    for c in RANGES:
        df[c] = np.mean([r[c].values for r in runs], axis=0)
    return df


def main():
    name = sys.argv[1]
    params = {}
    for a in sys.argv[2:]:
        k, v = a.split("=")
        try:
            v = float(v)
        except ValueError:
            pass
        params[k] = v
    df = build_avg(params, str(params.pop("maps", "test")).split("+"))
    out = SUBMISSIONS / f"{name}.csv"
    out.parent.mkdir(exist_ok=True)
    df[["image_id", "pa_deg", "fl_mm", "mt_mm"]].round(3).to_csv(out, index=False)
    print(df.groupby("layout")[["pa_deg", "fl_mm", "mt_mm"]].median().round(2))
    print("fallback rows:", int((~df.ok).sum()), "| video runs >1:", int((df.run.value_counts() > 1).sum()))
    print("wrote", out)


if __name__ == "__main__":
    main()