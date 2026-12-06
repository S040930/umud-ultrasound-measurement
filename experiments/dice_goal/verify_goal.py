"""Final check of the two validation Dice targets on the leak-audited split.

    python verify_goal.py --fasc-ckpt .../fasc_best.pt --apo-ckpt .../apo_best.pt

Prints the canonical 512x512 Dice for both tasks and asserts Apo > 0.85 and
Fasc > 0.45.  Also re-checks that no exact, decoded-gray, dHash<=4 or
texture>=0.90 pair crosses the train/validation boundary.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

import eval_final

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def audit(rows):
    out = {}
    for task in ("apo", "fasc"):
        sub = [r for r in rows if r["task"] == task]
        tr = [r for r in sub if r["split"] == "train"]
        va = [r for r in sub if r["split"] == "validation"]
        dhash = {}
        for r in sub:
            v = np.array([c == "1" for c in bin(int(r["dhash"], 16))[2:].zfill(64)])
            dhash.setdefault(r["split"], []).append(v)
        T = np.stack(dhash["train"])
        V = np.stack(dhash["validation"])
        mind = []
        for i in range(0, len(V), 64):
            mind.append((V[i:i + 64, None, :] != T[None, :, :]).sum(2).min(1))
        mind = np.concatenate(mind)
        out[task] = dict(
            n_train=len(tr), n_val=len(va),
            exact_file_cross=len({r["image_sha256"] for r in tr} & {r["image_sha256"] for r in va}),
            exact_gray_cross=len({r["decoded_gray_sha256"] for r in tr} & {r["decoded_gray_sha256"] for r in va}),
            dhash_le4_cross=int((mind <= 4).sum()),
            group_cross=len({r["group_id"] for r in tr} & {r["group_id"] for r in va}),
            component_cross=len({r["component_id"] for r in tr} & {r["component_id"] for r in va}),
        )
    return out


def evaluate(task, ckpt, input_mode, prep):
    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == task and r["split"] == "validation" and r["kept"] == "1"]
    prep = "artifacts/prep/clean_split_512" if input_mode == "canonical" else prep
    d = np.load(ROOT / prep / f"{task}.npz")
    X, split, names = d["X"], d["split"], d["names"]
    va = np.nonzero(split == "validation")[0]
    assert [str(names[j]) for j in va] == [r["image_id"] for r in rows]
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    m = builder(ck["encoder"], **kw)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m = m.cuda().eval()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if ck.get("clahe") else None
    ds = []
    with torch.no_grad():
        for j, r in zip(va, rows):
            img = clahe.apply(X[j]) if clahe is not None else X[j]
            x = torch.from_numpy(img.astype(np.float32) / 255)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.sigmoid(m(x)).float().cpu().numpy()[0, 0]
            if input_mode == "native":
                p = cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR)
            ds.append(eval_final.dice(p > 0.5, eval_final.mask512(ROOT / r["mask_path"])))
    return dict(task=task, ckpt=str(ckpt), epoch=int(ck.get("epoch", 0)),
                input=input_mode, n=len(ds), dice_canonical=float(np.mean(ds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasc-ckpt", required=True)
    ap.add_argument("--apo-ckpt", required=True)
    ap.add_argument("--apo-prep", default="artifacts/prep/clean_split_box")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["kept"] == "1"]
    a = audit(rows)
    print("leakage audit:", json.dumps(a, indent=2))
    assert all(v == 0 for t in a.values() for k, v in t.items() if k.endswith("cross")), "leakage!"
    fasc = evaluate("fasc", args.fasc_ckpt, "canonical", "artifacts/prep/clean_split_512")
    apo = evaluate("apo", args.apo_ckpt, "native", args.apo_prep)
    print(json.dumps(dict(fasc=fasc, apo=apo), indent=2))
    result = dict(audit=a, fasc=fasc, apo=apo,
                  fasc_target=0.45, apo_target=0.85,
                  fasc_pass=fasc["dice_canonical"] > 0.45,
                  apo_pass=apo["dice_canonical"] > 0.85)
    (ROOT / "analysis/fasc_optimization/verify_goal.json").write_text(json.dumps(result, indent=2))
    print("FASC", result["fasc_pass"], "APO", result["apo_pass"])
    assert result["fasc_pass"] and result["apo_pass"], "goal not met"


if __name__ == "__main__":
    main()
