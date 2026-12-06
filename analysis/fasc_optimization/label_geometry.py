"""FASC label geometry audit: native sizes, widths, components, and 512-grid rendering."""
import csv
import os
import sys
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MANIFEST = os.path.join(ROOT, 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv')
OUT = os.path.join(ROOT, 'analysis/fasc_optimization/label_geometry.csv')


def thin(img):
    """Zhang-Suen thinning, vectorized."""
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


def mask_at(path, size=(512, 512)):
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert('L').resize(size, mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127))


def stats(mask):
    fg = int(mask.sum())
    if fg == 0:
        return dict(fg=0, ncomp=0, largest_frac=0.0, skel=0, width=0.0, max_width=0.0)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    dt = ndimage.distance_transform_edt(mask)
    sk = thin(mask)
    skn = int(sk.sum())
    return dict(fg=fg, ncomp=int(n), largest_frac=float(sizes.max() / fg),
                skel=skn, width=fg / skn if skn else 0.0,
                max_width=float(2 * dt.max()))


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r['task'] == 'fasc' and r['kept'] == '1']
    out = []
    for i, r in enumerate(rows):
        ip = os.path.join(ROOT, r['image_path'])
        mp = os.path.join(ROOT, r['mask_path'])
        with Image.open(ip) as im:
            isz = im.size
        with Image.open(mp) as im:
            msz = im.size
            native = np.asarray(im.convert('L')) > 127
        ns = stats(native)
        m512 = mask_at(mp)
        s512 = stats(m512)
        out.append(dict(
            image_id=r['image_id'], split=r['split'], group_id=r['group_id'],
            image_w=isz[0], image_h=isz[1], mask_w=msz[0], mask_h=msz[1],
            mask_ratio=round(msz[0] / msz[1], 4), image_ratio=round(isz[0] / isz[1], 4),
            native_fg=ns['fg'], native_ncomp=ns['ncomp'], native_largest_frac=round(ns['largest_frac'], 4),
            native_skel=ns['skel'], native_width=round(ns['width'], 3), native_max_width=round(ns['max_width'], 3),
            grid_fg=s512['fg'], grid_ncomp=s512['ncomp'], grid_largest_frac=round(s512['largest_frac'], 4),
            grid_skel=s512['skel'], grid_width=round(s512['width'], 3), grid_max_width=round(s512['max_width'], 3),
            grid_fg_frac=round(s512['fg'] / 262144, 5),
        ))
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print('wrote', OUT, len(out))


if __name__ == '__main__':
    main()
