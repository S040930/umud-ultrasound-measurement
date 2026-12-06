"""Component-level FASC geometry: segment detection and orientation error on validation."""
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


def orientation(coords):
    if len(coords) < 2:
        return None
    c = coords - coords.mean(0)
    cov = c.T @ c
    w, v = np.linalg.eigh(cov)
    d = v[:, int(np.argmax(w))]
    return math.degrees(math.atan2(d[1], d[0])) % 180


def angdiff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def length(coords):
    if len(coords) < 2:
        return 0.0
    c = coords - coords.mean(0)
    cov = c.T @ c
    w, v = np.linalg.eigh(cov)
    d = v[:, int(np.argmax(w))]
    proj = c @ d
    return float(proj.max() - proj.min() + 1)


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    comp_rows = []
    img_rows = []
    for i, r in enumerate(rows):
        prob = np.load(os.path.join(PROB, os.path.splitext(r['image_id'])[0] + '.npy'), allow_pickle=False).astype(np.float32)
        gt = mask_array(os.path.join(ROOT, r['mask_path']))
        pred = prob > 0.5
        near_pred = ndimage.maximum_filter(pred.astype(np.uint8), size=5).astype(bool)  # 2 px
        near_gt = ndimage.maximum_filter(gt.astype(np.uint8), size=5).astype(bool)
        glab, gn = ndimage.label(gt, structure=np.ones((3, 3)))
        plab, pn = ndimage.label(pred, structure=np.ones((3, 3)))
        det = []; ang = []; lentr = []
        n_long = 0; n_det = 0
        for c in range(1, gn + 1):
            coords = np.argwhere(glab == c)
            L = length(coords); th = orientation(coords)
            if L < 10:
                continue
            n_long += 1
            hit = near_pred[glab == c].sum() / len(coords)
            detected = hit >= 0.5
            if detected:
                n_det += 1
                comp = glab == c
                comp_near = ndimage.maximum_filter(comp.astype(np.uint8), size=5).astype(bool)
                pcoords = np.argwhere(pred & comp_near)
                thp = orientation(pcoords)
                if thp is not None and th is not None:
                    ang.append(angdiff(th, thp))
                lentr.append(hit)
            det.append(hit)
        # predicted component purity
        p_hit = []
        for c in range(1, pn + 1):
            coords = np.argwhere(plab == c)
            if len(coords) < 10:
                continue
            p_hit.append(near_gt[plab == c].mean())
        img_rows.append(dict(image_id=r['image_id'], group_id=r['group_id'],
                             gt_long_components=n_long, gt_detected=n_det,
                             detection_rate=n_det / n_long if n_long else 0.0,
                             orientation_mae=float(np.mean(ang)) if ang else 0.0,
                             orientation_median=float(np.median(ang)) if ang else 0.0,
                             orientation_p90=float(np.percentile(ang, 90)) if ang else 0.0,
                             n_orientation=len(ang),
                             mean_component_hit=float(np.mean(det)) if det else 0.0,
                             pred_component_purity=float(np.mean(p_hit)) if p_hit else 0.0,
                             n_pred_components=len(p_hit)))
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    with open(os.path.join(OUTDIR, f'component_geometry{SUFFIX}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(img_rows[0])); w.writeheader(); w.writerows(img_rows)
    num = [k for k in img_rows[0] if k not in ('image_id', 'group_id')]
    summary = {k: float(np.mean([r[k] for r in img_rows])) for k in num}
    summary['n_images'] = len(img_rows)
    print(json.dumps(summary, indent=2))
    with open(os.path.join(OUTDIR, f'component_geometry_summary{SUFFIX}.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
