"""Build the leak-audited 512x768 training arrays for the Dice goal.

Uses only `kept=1` rows from the pre-registered similarity090 v2 manifest
(0 cross-split image pairs >=0.90, 0 dHash pairs <=4).  X is taken from the
existing `refprep05` arrays (INTER_AREA to 512x768).  Labels are rebuilt from
the native masks under one of two rules:

  --label 05   INTER_AREA > 0.5 (the public ensemble's density).  For large
               mask canvases a 1-px line survives only fractionally, so the
               512x768 target is a broken dotted line.
  --label box  the canonical V4/V5 rule: INTER_AREA > 0 when the native mask
               is larger than the 512x768 grid in either dimension, otherwise
               NEAREST > 127.  Keeps annotated lines continuous.

Output: artifacts/prep/clean_split{,_box}/{apo,fasc}.npz with
    X (uint8 N,512,768), Y (uint8 N,512,768), names, split (str),
    group_id (str), component_id (str)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
SRC = ROOT / "artifacts/prep/refprep05"
H, W = 512, 768


def read_manifest():
    import csv
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["05", "box"], default="05")
    ap.add_argument("--tasks", default="apo,fasc")
    ap.add_argument("--grid", choices=["1152", "960", "768", "512"], default="768",
                    help="768 = 512x768; 512 = 512x512; 960 = 640x960; 1152 = 768x1152")
    args = ap.parse_args()
    if args.grid == "512":
        out = ROOT / "artifacts/prep/clean_split_512"
    elif args.grid == "960":
        out = ROOT / "artifacts/prep/clean_split_960"
    elif args.grid == "1152":
        out = ROOT / "artifacts/prep/clean_split_1152"
    else:
        out = ROOT / ("artifacts/prep/clean_split" if args.label == "05" else "artifacts/prep/clean_split_box")
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_manifest() if r["kept"] == "1"]
    for task in args.tasks.split(","):
        d = np.load(SRC / f"{task}.npz")
        names = [str(n) for n in d["names"]]
        index = {n: i for i, n in enumerate(names)}
        sub = [r for r in rows if r["task"] == task]
        assert len({r["image_id"] for r in sub}) == len(sub), "duplicate ids"
        idx = np.array([index[r["image_id"]] for r in sub])
        H, W = {"512": (512, 512), "960": (640, 960), "1152": (768, 1152)}.get(
            args.grid, (512, 768))
        if args.grid != "768":
            X = np.zeros((len(sub), H, W), np.uint8)
            for k, r in enumerate(sub):
                g = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
                X[k] = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        else:
            X = d["X"][idx]
        if args.label == "05" and args.grid == "768":
            Y = d["Y"][idx]
        else:
            Y = np.zeros((len(sub), H, W), np.uint8)
            for k, r in enumerate(sub):
                m = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
                big = m.shape[1] > W or m.shape[0] > H
                a = cv2.resize((m > 127).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
                Y[k] = (a > (0.0 if big else 0.5)).astype(np.uint8)
            print(f"{task}: rebuilt labels rule=box grid={args.grid}", flush=True)
        # canonical V4/V5 512x512 label for model selection and reporting
        if args.grid == "512":
            Y512 = Y
        else:
            Y512 = np.zeros((len(sub), 512, 512), np.uint8)
            for k, r in enumerate(sub):
                m = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
                mode = cv2.INTER_AREA if m.shape[1] > 512 or m.shape[0] > 512 else cv2.INTER_NEAREST
                a = cv2.resize(m, (512, 512), interpolation=mode)
                Y512[k] = (a > (0 if mode == cv2.INTER_AREA else 127)).astype(np.uint8)
        split = np.array([r["split"] for r in sub])
        gid = np.array([r["group_id"] for r in sub])
        cid = np.array([r["component_id"] for r in sub])
        nm = np.array([r["image_id"] for r in sub])
        tr, va = split == "train", split == "validation"
        assert not (set(gid[tr]) & set(gid[va])), f"{task}: dHash group crosses split"
        assert not (set(cid[tr]) & set(cid[va])), f"{task}: component crosses split"
        assert len(set(nm[tr]) & set(nm[va])) == 0
        np.savez_compressed(out / f"{task}.npz", X=X, Y=Y, Y512=Y512, names=nm, split=split,
                            group_id=gid, component_id=cid)
        print(f"{task}: n={len(sub)} train={tr.sum()} val={va.sum()} "
              f"fg={Y.mean():.6f} groups={len(set(gid))} components={len(set(cid))}",
              flush=True)


if __name__ == "__main__":
    main()
