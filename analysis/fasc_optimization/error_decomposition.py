"""Decompose FASC validation error: width, local shift, coverage, extra responses, ridge post-processing."""
import csv
import json
import os
import random
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MANIFEST = os.path.join(ROOT, 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv')
PROB = os.environ.get('FASC_PROB_DIR', os.path.join(ROOT, 'analysis/fasc_optimization/remote/probabilities'))
SUFFIX = os.environ.get('FASC_OUT_SUFFIX', '')
GEO = os.path.join(ROOT, 'analysis/fasc_optimization/label_geometry.csv')
OUTDIR = os.path.join(ROOT, 'analysis/fasc_optimization')


def mask_array(path, size=(512, 512)):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert('L').resize(size, mode))
        return a > (0 if mode == Image.Resampling.BOX else 127)


def thin(img):
    img = img.astype(np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            p2, p3, p4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            p8, p9 = p[1:-1, :-2], p[:-2, :-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                cond = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if cond.any():
                img[cond] = 0
                changed = True
    return img.astype(bool)


def dice(tp, ps, ys):
    return (2 * tp + 1) / (ps + ys + 1)


def best_shift(pred, gt, radius=6):
    ys = int(gt.sum()); ps = int(pred.sum())
    best_tp, best = -1, (0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            p = np.roll(np.roll(pred, dy, 0), dx, 1)
            tp = int(np.count_nonzero(p & gt))
            if tp > best_tp:
                best_tp, best = tp, (dx, dy)
    return best_tp, best, ps, ys


def comp_coverage(gt, pred, radius):
    """Area-weighted fraction of GT components with prediction within radius."""
    lab, n = ndimage.label(gt, structure=np.ones((3, 3)))
    if n == 0:
        return 0.0, 0, 0
    near = ndimage.maximum_filter(pred.astype(np.uint8), size=2 * radius + 1).astype(bool)
    sizes = np.bincount(lab.ravel())[1:]
    hit = np.bincount(lab[near & gt].ravel(), minlength=n + 1)[1:] if (near & gt).any() else np.zeros(n, int)
    covered = hit > 0
    return float(sizes[covered].sum() / sizes.sum()), int(covered.sum()), int(n)


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    geo = {r['image_id']: r for r in csv.DictReader(open(GEO))}
    out = []
    rng = random.Random(0)
    for i, r in enumerate(rows):
        prob = np.load(os.path.join(PROB, os.path.splitext(r['image_id'])[0] + '.npy'), allow_pickle=False).astype(np.float32)
        gt = mask_array(os.path.join(ROOT, r['mask_path']))
        pred = prob > 0.5
        ys = int(gt.sum()); ps = int(pred.sum()); tp = int((pred & gt).sum())
        d = dice(tp, ps, ys)
        tp_bs, (bdx, bdy), ps_bs, ys_bs = best_shift(pred, gt)
        d_bs = dice(tp_bs, ps_bs, ys_bs)
        # tolerance recall/precision
        recall = {}; precision = {}
        for rad in (1, 2, 4):
            gd = ndimage.maximum_filter(gt.astype(np.uint8), size=2 * rad + 1).astype(bool)
            pd = ndimage.maximum_filter(pred.astype(np.uint8), size=2 * rad + 1).astype(bool)
            recall[rad] = float((gt & pd).sum() / max(ys, 1))
            precision[rad] = float((pred & gd).sum() / max(ps, 1))
        # distance distributions (cap 16)
        d_to_pred = ndimage.distance_transform_edt(~pred)
        d_to_gt = ndimage.distance_transform_edt(~gt)
        dg = d_to_pred[gt]; dp = d_to_gt[pred]
        # component coverage
        cov, ncov, ncomp = comp_coverage(gt, pred, 2)
        # widths and ridge post-processing
        gts = thin(gt); preds = thin(pred)
        width_gt = ys / max(int(gts.sum()), 1)
        width_pred = ps / max(int(preds.sum()), 1)
        ridge = {}
        for t in (0.1, 0.2, 0.3, 0.5):
            b = prob > t
            sk = thin(b)
            k = int(sk.sum()); ktp = int((sk & gt).sum())
            ridge[str(t)] = dict(dice=dice(ktp, k, ys), precision=ktp / max(k, 1), recall=ktp / max(ys, 1), width=float(b.sum() / max(k, 1)))
        # jitter ceiling: shift each GT component by a random +-1 px vector, 3 draws
        lab, n = ndimage.label(gt, structure=np.ones((3, 3)))
        jd = []
        for _ in range(3):
            jg = np.zeros_like(gt)
            for c in range(1, n + 1):
                comp = lab == c
                jg |= np.roll(np.roll(comp, rng.choice((-1, 0, 1)), 0), rng.choice((-1, 0, 1)), 1)
            jd.append(dice(int((jg & gt).sum()), int(jg.sum()), ys))
        out.append(dict(image_id=r['image_id'], group_id=r['group_id'],
                        mask_w=geo[r['image_id']]['mask_w'], mask_h=geo[r['image_id']]['mask_h'],
                        image_w=geo[r['image_id']]['image_w'], image_h=geo[r['image_id']]['image_h'],
                        dice=d, tp=tp, fp=ps - tp, fn=ys - tp, gt_px=ys, pred_px=ps,
                        best_shift_dx=bdx, best_shift_dy=bdy, dice_best_shift=d_bs,
                        recall_1=recall[1], recall_2=recall[2], recall_4=recall[4],
                        precision_1=precision[1], precision_2=precision[2], precision_4=precision[4],
                        gt_dist_mean=float(dg.mean()), gt_dist_p50=float(np.median(dg)), gt_dist_p90=float(np.percentile(dg, 90)),
                        pred_dist_mean=float(dp.mean()), pred_dist_p50=float(np.median(dp)), pred_dist_p90=float(np.percentile(dp, 90)),
                        gt_comp_cov_2=cov, gt_comp_cov_n=ncov, gt_ncomp=ncomp,
                        width_gt=width_gt, width_pred=width_pred,
                        ridge_01_dice=ridge['0.1']['dice'], ridge_02_dice=ridge['0.2']['dice'],
                        ridge_03_dice=ridge['0.3']['dice'], ridge_05_dice=ridge['0.5']['dice'],
                        ridge_01_width=ridge['0.1']['width'], ridge_02_width=ridge['0.2']['width'],
                        ridge_03_width=ridge['0.3']['width'], ridge_05_width=ridge['0.5']['width'],
                        jitter_ceiling=float(np.mean(jd))))
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    with open(os.path.join(OUTDIR, f'error_decomposition{SUFFIX}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print('wrote', len(out))


if __name__ == '__main__':
    main()
