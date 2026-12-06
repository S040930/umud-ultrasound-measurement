#!/usr/bin/env python3
"""Summarize paired per-image deltas, resampling audited similarity components."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=['apo', 'fasc'])
    p.add_argument('--per-image', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--replicates', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    with args.per_image.open(newline='') as f:
        rows = list(csv.DictReader(f))
    with args.manifest.open(newline='') as f:
        manifest = [r for r in csv.DictReader(f) if r['task'] == args.task and r['kept'] == '1' and r['split'] == 'validation']
    components = {r['image_id']:r['component_id'] for r in manifest}
    if len(rows) != len(components) or set(components) != {r['image_id'] for r in rows}:
        raise ValueError('Per-image IDs do not match the audited validation set')
    groups = defaultdict(list)
    delta = np.array([float(r['delta']) for r in rows])
    for row, value in zip(rows, delta):
        groups[components[row['image_id']]].append(value)
    grouped = np.array([(sum(v),len(v)) for v in groups.values()])
    rng = np.random.default_rng(args.seed)
    # Batch replicates to bound memory independently of sample count.
    samples = []
    for start in range(0,args.replicates,1000):
        indices = rng.integers(0,len(grouped),size=(min(1000,args.replicates-start),len(grouped)))
        selected = grouped[indices]
        samples.extend((selected[:,:,0].sum(1)/selected[:,:,1].sum(1)).tolist())
    result = {'task':args.task, 'images':len(rows), 'components':len(groups), 'improved':int((delta>0).sum()), 'tied':int((delta==0).sum()), 'worse':int((delta<0).sum()), 'mean_delta':float(delta.mean()), 'median_delta':float(np.median(delta)), 'component_bootstrap_95_percent':np.quantile(samples,[.025,.975]).tolist(), 'replicates':args.replicates, 'seed':args.seed}
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
