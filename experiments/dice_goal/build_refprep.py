"""Build the intermediate ``refprep05`` arrays used by ``build_clean_prep.py``.

The original project inherited these arrays from an earlier preprocessing run;
they are not part of the public export.  This script recreates the two fields
that ``build_clean_prep.py`` needs:

  X  uint8 (N, 512, 768)  image, INTER_AREA resize
  Y  uint8 (N, 512, 768)  native mask, INTER_AREA resize > 0.5
  names  image ids in manifest order

Only ``kept=1`` rows of the leak-audited similarity090_v2 manifest are written.

    python experiments/dice_goal/build_refprep.py
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
OUT = ROOT / "artifacts/prep/refprep05"
SIZES = {"512x768": (512, 768), "384x576": (384, 576)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=list(SIZES), default="512x768")
    args = ap.parse_args()
    H, W = SIZES[args.size]
    out = OUT if args.size == "512x768" else ROOT / f"artifacts/prep/refprep05_{args.size.split('x')[0]}"
    out.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["kept"] == "1"]
    for task in ("apo", "fasc"):
        sub = [r for r in rows if r["task"] == task]
        if not sub:
            raise SystemExit(f"no kept rows for task {task}")
        X = np.zeros((len(sub), H, W), np.uint8)
        Y = np.zeros((len(sub), H, W), np.uint8)
        for k, r in enumerate(sub):
            img = cv2.imread(str(ROOT / r["image_path"]), cv2.IMREAD_GRAYSCALE)
            msk = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if img is None or msk is None:
                raise FileNotFoundError(r["image_path"] if img is None else r["mask_path"])
            X[k] = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            a = cv2.resize((msk > 127).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            Y[k] = (a > 0.5).astype(np.uint8)
        names = np.array([r["image_id"] for r in sub])
        group = np.array([r["group_id"] for r in sub])
        np.savez_compressed(out / f"{task}.npz", X=X, Y=Y, names=names, group=group)
        print(f"{task}: {len(sub)} images -> {out / (task + '.npz')}")


if __name__ == "__main__":
    main()
