"""Validation proxy for FL selection rules (host protocol: three fascicles
chosen to minimise extrapolation) versus the current length-weighted median.

For each model and rule, error is measured against the SAME rule applied to the
GT fascicle mask through the same APO.  Also reports error against the public
notebook's centre*0.9 target, which is the only LB-calibrated FL definition.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from umud.paths import CACHE, TEST_DIR

from fl_selection_study import segment_table, rules

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
APO_DIR = ROOT / "analysis/fasc_optimization/remote_apo_val"
MM = 0.09


def mask512(path):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > 512 or im.height > 512 else Image.Resampling.NEAREST
        a = np.asarray(im.convert("L").resize((512, 512), mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


def resize512(p):
    return np.asarray(Image.fromarray(p.astype(np.float32), mode="F")
                      .resize((512, 512), Image.Resampling.BILINEAR))


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == "fasc" and r["kept"] == "1" and r["split"] == "validation"]
    dirs = {"tversky": HERE / "valmaps/tversky", "box": HERE / "valmaps/box",
            "refpub": ROOT / "analysis/fasc_optimization/reference_eval/probabilities",
            "baseline": ROOT / "analysis/fasc_optimization/remote/probabilities"}
    recs = []
    for i, r in enumerate(rows, 1):
        name = r["image_id"]
        stem = Path(name).stem
        pa_map = resize512(np.load(APO_DIR / (stem + ".npy")).astype(np.float32))
        gt = mask512(ROOT / r["mask_path"])
        Sg = segment_table(pa_map, gt, MM, MM)
        if Sg is None:
            Sg = np.zeros((0, 5))
        for model, d in dirs.items():
            f = d / (stem + ".npy")
            if not f.exists():
                f = d / (name + ".npy")
            if not f.exists():
                continue
            pf = np.load(f).astype(np.float32)
            if pf.shape != (512, 512):
                pf = resize512(pf)
            Sp = segment_table(pa_map, pf, MM, MM)
            if Sp is None:
                Sp = np.zeros((0, 5))
            for col, cname in ((3, "inner"), (4, "centre")):
                rp = rules(Sp, col)
                rg = rules(Sg, col)
                for k in rp:
                    if k not in rg:
                        continue
                    recs.append(dict(image_id=name, model=model, defn=cname, rule=k,
                                     pred=rp[k], gt_val=rg[k],
                                     gt_wmed=rg.get("wmed", np.nan)))
        if i % 50 == 0:
            print(i, flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(HERE / "val_fl_rules.csv", index=False)
    print("wrote", df.shape)
    print("\nsame-rule MAE (mm):")
    tab = df.groupby(["model", "defn", "rule"]).apply(
        lambda g: (g.pred - g.gt_val).abs().mean(), include_groups=False).unstack(0)
    print(tab.round(2).to_string())
    print("\nagainst public centre*wmed (x0.9) target:")
    gt090 = df[(df.model == "tversky") & (df.defn == "centre") & (df.rule == "wmed")][["image_id", "gt_val"]].copy()
    gt090["target"] = gt090.gt_val * 0.9
    m = df.merge(gt090[["image_id", "target"]], on="image_id")
    tab2 = m.groupby(["model", "defn", "rule"]).apply(
        lambda g: (g.pred - g.target).abs().mean(), include_groups=False).unstack(0)
    print(tab2.round(2).to_string())


if __name__ == "__main__":
    main()
