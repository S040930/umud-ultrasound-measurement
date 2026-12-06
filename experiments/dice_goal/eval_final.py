"""Final Dice evaluation on the clean similarity090 v2 validation fold.

Three label protocols, all per-image mean with +1 smoothing, prob > 0.5:
  dice512box : the project's canonical protocol (V4/V5): mask resized to
               512x512 with BOX (>0) when the native side exceeds 512, else
               NEAREST (>127); prediction probability resized to 512x512.
  dice_grid  : training grid 512x768 against refprep05 labels (>0.5 after
               INTER_AREA), i.e. what train_native.py reports each epoch.
  dice_native: probability resized to the native mask canvas, mask >127.

    python eval_final.py --task fasc --ckpt .../fasc_best.pt --name fasc_e40
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv"


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1))


def mask512(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mode = cv2.INTER_AREA if im.shape[1] > 512 or im.shape[0] > 512 else cv2.INTER_NEAREST
    a = cv2.resize(im, (512, 512), interpolation=mode)
    return a > (0 if mode == cv2.INTER_AREA else 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["apo", "fasc"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--flip", action="store_true", help="h-flip TTA (off by default)")
    ap.add_argument("--input", default="native", choices=["native", "canonical"],
                    help="native: training-grid image, resize probability to 512x512; "
                         "canonical: feed the 512x512 grid directly")
    ap.add_argument("--prep", default="artifacts/prep/clean_split_box",
                    help="array folder for --input native; match the model's training grid")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["task"] == args.task and r["split"] == "validation" and r["kept"] == "1"]
    prep = args.prep if args.input == "native" else "artifacts/prep/clean_split_512"
    d = np.load(ROOT / prep / f"{args.task}.npz")
    X, Y, split, names = d["X"], d["Y"], d["split"], d["names"]
    va = np.nonzero(split == "validation")[0]
    assert [str(names[j]) for j in va] == [r["image_id"] for r in rows], "row order mismatch"
    if args.limit:
        va, rows = va[:args.limit], rows[:args.limit]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arch = ck.get("arch")
    builder = {"unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}.get(arch, smp.Unet)
    kw = dict(encoder_weights=None, in_channels=1, classes=1)
    if arch != "deeplabv3plus":
        kw["decoder_attention_type"] = ck.get("attn")
    model = builder(ck["encoder"], **kw)
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model = model.cuda().eval()
    print(f"{args.name}: epoch {ck.get('epoch')} ckpt_val_dice {ck.get('val_dice')}", flush=True)

    recs = []
    for n, (j, r) in enumerate(zip(va, rows), 1):
        img = clahe.apply(X[j]) if clahe is not None else X[j]
        x = torch.from_numpy(img.astype(np.float32) / 255)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x)).float()
            if args.flip:
                p = (p + torch.sigmoid(model(x.flip(-1))).float().flip(-1)) / 2
        p = p.cpu().numpy()[0, 0]
        g = Y[j] > 0
        q = p > 0.5
        mask = cv2.imread(str(ROOT / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        qn = cv2.resize(p, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
        gn = mask > 127
        qb = p > 0.5 if args.input == "canonical" else cv2.resize(p, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5
        gb = mask512(ROOT / r["mask_path"])
        tp = (q & g).sum()
        recs.append(dict(image_id=r["image_id"],
                         dice512box=dice(qb, gb),
                         dice_grid=dice(q, g),
                         dice_native=dice(qn, gn),
                         prec_grid=float((tp + 1e-6) / (q.sum() + 1e-6)),
                         rec_grid=float((tp + 1e-6) / (g.sum() + 1e-6)),
                         mask_w=int(mask.shape[1]), mask_h=int(mask.shape[0])))
        if n % 100 == 0:
            print(f"infer {n}/{len(va)}", flush=True)

    summary = dict(name=args.name, task=args.task, n=len(recs), epoch=int(ck.get("epoch", 0)),
                   input=args.input)
    for k in ("dice512box", "dice_grid", "dice_native"):
        summary[k] = float(np.mean([r[k] for r in recs]))
    summary["prec_grid"] = float(np.mean([r["prec_grid"] for r in recs]))
    summary["rec_grid"] = float(np.mean([r["rec_grid"] for r in recs]))
    by = {}
    for r in recs:
        by.setdefault(f"{r['mask_w']}x{r['mask_h']}", []).append(r["dice512box"])
    summary["dice512box_by_mask_size"] = {k: [len(v), float(np.mean(v))]
                                          for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))}
    out_dir = ROOT / "analysis/fasc_optimization"
    with open(out_dir / f"eval_{args.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    (out_dir / f"eval_{args.name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
