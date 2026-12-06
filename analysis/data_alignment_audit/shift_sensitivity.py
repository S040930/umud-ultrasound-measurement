"""Compare positive area and exact Dice after controlled label translations.

Streams validation masks one at a time; no prediction or score tuning involved.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
import time
import resource

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/preprocessing'))
from run import mask_array

start = time.perf_counter()
manifest = ROOT / 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
rows = [r for r in csv.DictReader(manifest.open()) if r['kept'] == '1' and r['split'] == 'validation']
results = []
for row in rows:
    mask = mask_array(ROOT / row['mask_path'], (512, 512)).astype(bool)
    area = int(mask.sum())
    out = {'task': row['task'], 'image_id': row['image_id'], 'group_id': row['component_id'], 'positive_pixels': area}
    for delta in (1, 2, 4):
        shifted = np.zeros_like(mask)
        shifted[delta:, :] = mask[:-delta, :]
        out[f'vertical_{delta}_dice'] = (2 * int((mask & shifted).sum()) + 1) / (area + int(shifted.sum()) + 1)
    results.append(out)
outdir = ROOT / 'analysis/data_alignment_audit'
with (outdir / 'shift_sensitivity_per_image.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
summary = {}
for task in ('apo', 'fasc'):
    items = [r for r in results if r['task'] == task]
    summary[task] = {'n': len(items)}
    for metric in ('positive_pixels', 'vertical_1_dice', 'vertical_2_dice', 'vertical_4_dice'):
        values = np.array([r[metric] for r in items])
        groups = defaultdict(list)
        for r in items: groups[r['group_id']].append(r[metric])
        summary[task][metric] = {'mean': float(values.mean()), 'median': float(np.median(values)), 'group_mean': float(np.mean([np.mean(v) for v in groups.values()]))}
summary['runtime_seconds'] = time.perf_counter() - start
summary['peak_rss_platform_units'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(outdir / 'shift_sensitivity_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
