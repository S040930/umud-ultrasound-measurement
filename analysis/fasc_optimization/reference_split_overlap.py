"""Reproduce the reference notebook's dHash folds and measure overlap with our validation split."""
import csv
import json
import os
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
IMGDIR = os.path.join(ROOT, 'umud-dataset/fasc_imgs_v1/fasc_images_new_model_v1')
MANIFEST = os.path.join(ROOT, 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv')
REF_EVAL = os.path.join(ROOT, 'analysis/fasc_optimization/reference_eval/validation_per_image.csv')
OUT = os.path.join(ROOT, 'analysis/fasc_optimization/reference_split_overlap.json')


def dhash(g, n=16):
    s = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).ravel()


def groups_from_hashes(hs, max_dist=12):
    n = len(hs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    hs = np.array(hs, dtype=np.uint8)
    for i in range(n):
        d = (hs[i + 1:] != hs[i]).sum(1)
        for j in np.nonzero(d <= max_dist)[0] + i + 1:
            parent[find(j)] = find(i)
    return np.array([find(i) for i in range(n)])


def main():
    files = sorted(f for f in os.listdir(IMGDIR) if f.endswith('.tif'))
    print('images', len(files), flush=True)
    hs = []
    for i, f in enumerate(files):
        g = cv2.imread(os.path.join(IMGDIR, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(f)
        hs.append(dhash(g))
        if (i + 1) % 500 == 0:
            print('hash', i + 1, flush=True)
    grp = groups_from_hashes(hs)
    ug = np.random.default_rng(0).permutation(np.unique(grp))
    fold_of = {g: i % 5 for i, g in enumerate(ug)}
    fold = np.array([fold_of[g] for g in grp])
    index = {f: i for i, f in enumerate(files)}
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    ref = {r['image_id']: r for r in csv.DictReader(open(REF_EVAL))}
    out = []
    for r in rows:
        i = index[r['image_id']]
        out.append(dict(image_id=r['image_id'], group_id=r['group_id'], ref_fold=int(fold[i]),
                        ref_group=int(grp[i]), dice=float(ref[r['image_id']]['dice']),
                        recall=float(ref[r['image_id']]['recall']),
                        precision=float(ref[r['image_id']]['precision'])))
    leaked = [x for x in out if x['ref_fold'] != 0]
    held = [x for x in out if x['ref_fold'] == 0]
    # group-level
    groups = {}
    for x in out:
        groups.setdefault(x['group_id'], []).append(x)
    leaked_groups = [g for g, v in groups.items() if any(x['ref_fold'] != 0 for x in v)]
    summary = dict(
        n_images=len(out), n_groups=len(groups),
        images_in_ref_train=len(leaked), images_in_ref_holdout=len(held),
        image_leak_fraction=len(leaked) / len(out),
        groups_in_ref_train=len(leaked_groups), group_leak_fraction=len(leaked_groups) / len(groups),
        all_dice=float(np.mean([x['dice'] for x in out])),
        leaked_dice=float(np.mean([x['dice'] for x in leaked])) if leaked else None,
        heldout_dice=float(np.mean([x['dice'] for x in held])) if held else None,
        leaked_recall=float(np.mean([x['recall'] for x in leaked])) if leaked else None,
        heldout_recall=float(np.mean([x['recall'] for x in held])) if held else None,
        fold_counts=dict(Counter(x['ref_fold'] for x in out)),
        caveat='reproduced from archive-2/prep.py + train_seg.py seed 0, fold 0; cv2 dHash grouping')
    with open(OUT, 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, 'analysis/fasc_optimization/reference_split_overlap.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
