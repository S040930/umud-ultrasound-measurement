"""Evaluate the public reference Fasc checkpoint on our fixed validation split.

Reference: umud-two-u-nets-texture-angle-lb-0-30652.ipynb, fasc_resnet34_384x576_f0.pt.
Preprocessing follows the notebook: cv2 grayscale, INTER_AREA to 384x576, /255, h-flip TTA.
Evaluation follows our baseline: probability to 512x512, threshold 0.5, original 1-px masks.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import segmentation_models_pytorch as smp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def mask_array(path, size=(512, 512)):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert('L').resize(size, mode))
        return a > (0 if mode == Image.Resampling.BOX else 127)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=str, default=ROOT)
    p.add_argument('--manifest', type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'mps', 'cpu', 'cuda'])
    args = p.parse_args()
    root = os.path.abspath(args.root)
    out = os.path.abspath(args.output)
    if os.path.exists(out):
        raise FileExistsError(out)
    os.makedirs(out)
    os.makedirs(os.path.join(out, 'probabilities'))
    rows = [r for r in csv.DictReader(open(args.manifest)) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    if len(rows) != 418:
        raise ValueError(f'expected 418 validation rows, got {len(rows)}')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    encoder = ck.get('encoder', 'resnet34')
    size = tuple(ck.get('size', (384, 576)))
    model = smp.Unet(encoder, encoder_weights=None, in_channels=1, classes=1)
    missing, unexpected = model.load_state_dict(ck['state'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}')
    if args.device == 'auto':
        dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        dev = torch.device(args.device)
    model.to(dev).eval()
    torch.set_num_threads(4)
    records = []
    for i, r in enumerate(rows):
        gray = cv2.imread(os.path.join(root, r['image_path']), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(r['image_path'])
        x = cv2.resize(gray, (size[1], size[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        xt = torch.from_numpy(x)[None, None].to(dev)
        with torch.inference_mode():
            prob = (model(xt).sigmoid() + model(xt.flip(-1)).sigmoid().flip(-1)) / 2
        prob = prob[0, 0].float().cpu().numpy()
        prob512 = cv2.resize(prob, (512, 512), interpolation=cv2.INTER_LINEAR)
        gt = mask_array(os.path.join(root, r['mask_path']))
        pred = prob512 > 0.5
        tp = int((pred & gt).sum()); ps = int(pred.sum()); ys = int(gt.sum())
        near_gt = ndimage.maximum_filter(gt.astype(np.uint8), size=3).astype(bool)
        near_pred = ndimage.maximum_filter(pred.astype(np.uint8), size=3).astype(bool)
        rec = dict(image_id=r['image_id'], group_id=r.get('component_id', r['group_id']),
                   dice=(2 * tp + 1) / (ps + ys + 1), precision=tp / max(ps, 1), recall=tp / max(ys, 1),
                   precision_1=float((pred & near_gt).sum() / max(ps, 1)),
                   recall_1=float((gt & near_pred).sum() / max(ys, 1)),
                   tp=tp, fp=ps - tp, fn=ys - tp, gt_px=ys, pred_px=ps)
        rec['tolerance_f1'] = 2 * rec['precision_1'] * rec['recall_1'] / max(rec['precision_1'] + rec['recall_1'], 1e-6)
        records.append(rec)
        np.save(os.path.join(out, 'probabilities', os.path.splitext(r['image_id'])[0] + '.npy'), prob512.astype(np.float16))
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    with open(os.path.join(out, 'validation_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    groups = {}
    for r in records:
        groups.setdefault(r['group_id'], []).append(r)
    group_rows = [dict(group_id=k, n=len(v), **{m: float(np.mean([x[m] for x in v]))
                  for m in ('dice', 'precision', 'recall', 'precision_1', 'recall_1', 'tolerance_f1')})
                  for k, v in sorted(groups.items())]
    with open(os.path.join(out, 'validation_per_group.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0])); w.writeheader(); w.writerows(group_rows)
    summary = dict(
        completed=True, checkpoint=os.path.basename(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
        encoder=encoder, input_size=list(size), device=str(dev), n=len(records), n_groups=len(group_rows),
        image_mean={m: float(np.mean([r[m] for r in records]))
                    for m in ('dice', 'precision', 'recall', 'precision_1', 'recall_1', 'tolerance_f1')},
        group_mean={m: float(np.mean([r[m] for r in group_rows]))
                    for m in ('dice', 'precision', 'recall', 'precision_1', 'recall_1', 'tolerance_f1')},
        note='reference notebook does not report Dice; this is the public single-fold checkpoint measured on our split')
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
