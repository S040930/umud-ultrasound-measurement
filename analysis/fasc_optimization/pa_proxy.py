"""Length-stratified detection and PA-proxy orientation agreement for FASC validation."""
import csv
import json
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MANIFEST = os.path.join(ROOT, 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv')
PROB = os.environ.get('FASC_PROB_DIR', os.path.join(ROOT, 'analysis/fasc_optimization/remote/probabilities'))
SUFFIX = os.environ.get('FASC_OUT_SUFFIX', '')
OUTDIR = os.path.join(ROOT, 'analysis/fasc_optimization')


def mask_array(path, size=(512, 512)):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert('L').resize(size, mode))
        return a > (0 if mode == Image.Resampling.BOX else 127)


def pca(coords):
    c = coords - coords.mean(0)
    cov = c.T @ c
    w, v = np.linalg.eigh(cov)
    d = v[:, int(np.argmax(w))]
    proj = c @ d
    length = float(proj.max() - proj.min() + 1)
    angle = math.degrees(math.atan2(d[1], d[0])) % 180
    return length, angle


def circ_mean(angles, weights):
    if not len(angles):
        return None
    a = np.radians(np.array(angles) * 2)
    w = np.array(weights, dtype=float)
    s = (np.sin(a) * w).sum(); c = (np.cos(a) * w).sum()
    return (math.degrees(math.atan2(s, c)) / 2) % 180


def angdiff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    bins = [(10, 20), (20, 40), (40, 80), (80, 10000)]
    bin_stats = {f'{a}-{b}': dict(n=0, det=0, ang=[]) for a, b in bins}
    out = []
    for i, r in enumerate(rows):
        prob = np.load(os.path.join(PROB, os.path.splitext(r['image_id'])[0] + '.npy'), allow_pickle=False).astype(np.float32)
        gt = mask_array(os.path.join(ROOT, r['mask_path']))
        pred = prob > 0.5
        near_pred = ndimage.maximum_filter(pred.astype(np.uint8), size=5).astype(bool)
        near_gt = ndimage.maximum_filter(gt.astype(np.uint8), size=5).astype(bool)
        glab, gn = ndimage.label(gt, structure=np.ones((3, 3)))
        plab, pn = ndimage.label(pred, structure=np.ones((3, 3)))
        gts = []; dets = []
        for c in range(1, gn + 1):
            coords = np.argwhere(glab == c)
            L, th = pca(coords)
            if L < 10:
                continue
            hit = float(near_pred[glab == c].mean())
            detected = hit >= 0.5
            gts.append((L, th, coords, detected))
            for a, b in bins:
                if a <= L < b:
                    s = bin_stats[f'{a}-{b}']; s['n'] += 1
                    if detected:
                        s['det'] += 1
                        comp_near = ndimage.maximum_filter((glab == c).astype(np.uint8), size=5).astype(bool)
                        pc = np.argwhere(pred & comp_near)
                        if len(pc) >= 2:
                            _, thp = pca(pc); s['ang'].append(angdiff(th, thp))
            if detected:
                comp_near = ndimage.maximum_filter((glab == c).astype(np.uint8), size=5).astype(bool)
                pc = np.argwhere(pred & comp_near)
                if len(pc) >= 2:
                    _, thp = pca(pc)
                    dets.append((L, th, thp, hit))
        preds = []
        for c in range(1, pn + 1):
            coords = np.argwhere(plab == c)
            L, th = pca(coords)
            if L < 10:
                continue
            purity = float(near_gt[plab == c].mean())
            preds.append((L, th, purity))
        gw = circ_mean([x[1] for x in gts], [x[0] for x in gts]) if gts else None
        # pred weighted mean, all and only pure
        pw = circ_mean([x[1] for x in preds], [x[0] for x in preds]) if preds else None
        pure = [x for x in preds if x[2] >= 0.5]
        pwp = circ_mean([x[1] for x in pure], [x[0] for x in pure]) if pure else None
        # length coverage
        glen = sum(x[0] for x in gts); dlen = sum(x[0] for x in gts if x[3])
        out.append(dict(image_id=r['image_id'], group_id=r['group_id'],
                        n_gt=len(gts), n_pred=len(preds), n_det=sum(x[3] for x in gts),
                        detection_rate=sum(x[3] for x in gts) / len(gts) if gts else 0,
                        length_coverage=dlen / glen if glen else 0,
                        gt_mean_angle=gw if gw is not None else -1,
                        pred_mean_angle=pw if pw is not None else -1,
                        pred_pure_mean_angle=pwp if pwp is not None else -1,
                        pa_proxy_diff=angdiff(gw, pw) if (gw is not None and pw is not None) else -1,
                        pa_proxy_diff_pure=angdiff(gw, pwp) if (gw is not None and pwp is not None) else -1,
                        pred_purity=float(np.mean([x[2] for x in preds])) if preds else 0))
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    with open(os.path.join(OUTDIR, f'pa_proxy{SUFFIX}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    summary = {}
    for k in ('detection_rate', 'length_coverage', 'pa_proxy_diff', 'pa_proxy_diff_pure', 'pred_purity', 'n_gt', 'n_pred'):
        v = [r[k] for r in out if r[k] >= 0]
        summary[k] = dict(mean=float(np.mean(v)), median=float(np.median(v)), p90=float(np.percentile(v, 90)))
    summary['by_length'] = {}
    for k, s in bin_stats.items():
        summary['by_length'][k] = dict(n=s['n'], detection_rate=s['det'] / max(s['n'], 1),
                                       orientation_mae=float(np.mean(s['ang'])) if s['ang'] else None,
                                       n_angle=len(s['ang']))
    print(json.dumps(summary, indent=2))
    with open(os.path.join(OUTDIR, f'pa_proxy_summary{SUFFIX}.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
