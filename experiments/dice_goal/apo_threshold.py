"""Pick an Apo probability threshold on the TRAINING set, then apply to val.

Choosing a threshold on the validation images would be selection on the test
split; calibrating it on train keeps the val number honest.

    python apo_threshold.py --ckpt .../apo_best.pt --prep clean_split_box --n-train 250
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
THR = np.arange(0.25, 0.71, 0.05)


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
    ap.add_argument("--n-train", type=int, default=250)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["task"] == "apo" and r["kept"] == "1"]
    tr_rows = [r for r in rows if r["split"] == "train"]
    va_rows = [r for r in rows if r["split"] == "validation"]
    d = np.load(ROOT / args.prep / "apo.npz")
    X, split = d["X"], d["split"]
    tr = np.nonzero(split == "train")[0][::max(1, int((split == "train").sum() / args.n_train))]
    va = np.nonzero(split == "validation")[0]
    assert [r["image_id"] for r in tr_rows] == [str(n) for n in d["names"][np.nonzero(split == "train")[0]]]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    print("epoch", ck.get("epoch"), "ckpt val", ck.get("val_dice"))

    def probs(idx):
        out = []
        with torch.no_grad():
            for j in idx:
                x = torch.from_numpy(X[j].astype(np.float32) / 255)[None, None].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
                out.append(cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR))
        return out

    # map the absolute npz indices in the subset back to manifest rows
    name_to_row = {r["image_id"]: r for r in rows if r["split"] == "train"}
    tr_rows = [name_to_row[str(d["names"][j])] for j in tr]
    p_tr = probs(tr)
    g_tr = [mask512(ROOT / r["mask_path"]) for r in tr_rows]
    tr_scores = [np.mean([dice(p > t, g) for p, g in zip(p_tr, g_tr)]) for t in THR]
    for t, s in zip(THR, tr_scores):
        print(f"train thr {t:.2f} {s:.4f}")
    best_t = float(THR[int(np.argmax(tr_scores))])
    print("train-best threshold", best_t)

    p_va = probs(va)
    g_va = [mask512(ROOT / r["mask_path"]) for r in va_rows]
    va_05 = np.mean([dice(p > 0.5, g) for p, g in zip(p_va, g_va)])
    va_bt = np.mean([dice(p > best_t, g) for p, g in zip(p_va, g_va)])
    print(f"val @0.50 {va_05:.4f}   val @train-best {best_t:.2f} {va_bt:.4f}")


if __name__ == "__main__":
    main()
