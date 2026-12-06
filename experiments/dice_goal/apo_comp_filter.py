"""Pick a minimum-component-area filter on TRAIN, then apply it to val.

Small predicted components (dotted fragments / spurious specks) cost precision
on the 512x512 canonical grid.  The filter size is chosen on training images so
the validation number stays honest.

    python apo_comp_filter.py --ckpt .../apo_best.pt --prep clean_split_box --n-train 300
"""
import argparse
import csv

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"
AREAS = [0, 10, 20, 30, 40, 60, 80, 120]


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prep", default="artifacts/prep/clean_split_box")
    ap.add_argument("--n-train", type=int, default=300)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["task"] == "apo" and r["kept"] == "1"]
    tr_rows = [r for r in rows if r["split"] == "train"]
    va_rows = [r for r in rows if r["split"] == "validation"]
    d = np.load(ROOT / args.prep / "apo.npz")
    X, split, names = d["X"], d["split"], d["names"]
    tr_all = np.nonzero(split == "train")[0]
    tr = tr_all[::max(1, len(tr_all) // args.n_train)]
    va = np.nonzero(split == "validation")[0]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()

    def dice_at(idx, rowmap):
        out = {a: [] for a in AREAS}
        with torch.no_grad():
            for j in idx:
                x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
                q = (cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                g = mask512(ROOT / rowmap[str(names[j])]["mask_path"])
                n, lab, st, _ = cv2.connectedComponentsWithStats(q, connectivity=8)
                areas = st[1:, cv2.CC_STAT_AREA]
                for a in AREAS:
                    keep = np.zeros_like(q)
                    for c in np.nonzero(areas >= a)[0] + 1:
                        keep[lab == c] = 1
                    out[a].append(dice(keep, g))
        return {a: float(np.mean(v)) for a, v in out.items()}

    name_to_tr = {r["image_id"]: r for r in tr_rows}
    name_to_va = {r["image_id"]: r for r in va_rows}
    tr_s = dice_at(tr, name_to_tr)
    print("train:", tr_s)
    best_a = max(AREAS, key=lambda a: tr_s[a])
    print("train-best area", best_a)
    va_s = dice_at(va, name_to_va)
    print("val:", va_s)
    print(f"val @0 {va_s[0]:.4f}  val @train-best({best_a}) {va_s[best_a]:.4f}")


if __name__ == "__main__":
    main()
