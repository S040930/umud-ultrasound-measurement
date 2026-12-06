"""Diagnostic GT interventions; re-run intersections and aggregation after every edit."""
import _bootstrap  # noqa: F401
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from audit_chain import G, label, load_map, find_map, trace
from val_segment_gap import match


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stages',type=Path,required=True)
    parser.add_argument('--apo-maps',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1);begin=time.monotonic()
    records={}
    with (a.stages/'per_image.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['arm']!='label_oracle' and r['route']=='canonical_probability':
                records.setdefault(r['image_id'],[]).append(r)
    import csv
    with (a.root/'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv').open() as f:
        manifest={r['image_id']:r for r in csv.DictReader(f) if r['task']=='fasc' and r['kept']=='1' and r['split']=='validation'}
    results=[]
    for name,arms in records.items():
        apo=cv2.resize(load_map(find_map(a.apo_maps,name),'apo'),(512,512))
        curves=G.aponeuroses(apo,.09,.09)
        gt=trace(label(a.root/manifest[name]['mask_path'],(512,512)),curves)
        g=np.asarray(gt['segments'],dtype=float).reshape(-1,7)
        for r in arms:
            pred=np.asarray(r['segments'],dtype=float).reshape(-1,7)
            pairs=match(g,pred)
            variants={'actual':pred[:,:4].copy(), 'matched_only':pred[sorted(pairs.values()),:4].copy(),
                      'detected_gt_only':g[sorted(pairs),:4].copy(),
                      'sine_median_guard':pred[:,:4].copy()}
            for variant in ('angle','position','angle_position','length'):
                raw=pred[:,:4].copy()
                for i,j in pairs.items():
                    if variant in ('angle','angle_position'):raw[j,2]=g[i,2]
                    if variant in ('position','angle_position'):raw[j,:2]=g[i,:2]
                    if variant=='length':raw[j,3]=g[i,3]
                variants[variant+'_oracle']=raw
            for variant,raw in variants.items():
                # Real code recomputes PA, polynomial roots, FL validity and weighted selection.
                with patch.object(G,'aponeuroses',return_value=curves),patch.object(G,'fascicle_segments',return_value=raw):
                    options=dict(pa_mode='median') if variant=='sine_median_guard' else {}
                    result=G.measure(apo,np.zeros((1,1)),.09,.09,pa_at=.9,fl_mode='extend_centre',fl_factor=.9,**options)
                if variant=='sine_median_guard':
                    # Keep deployed PA. Median angle affects only FL's no-intersection branch.
                    result['pa_deg']=r['measured_pa']
                if variant=='actual' and not np.allclose([result['pa_deg'],result['fl_mm']],
                                                        [r['measured_pa'],r['measured_fl']],rtol=0,atol=1e-8):
                    raise ValueError(f'Failed actual-measurement reproduction: {name}')
                results.append(dict(image_id=name,component_id=r['component_id'],arm=r['arm'],variant=variant,
                                    pa_error=abs(result['pa_deg']-gt['pa']),fl_error=abs(result['fl_mm']-gt['fl']),
                                    pred_ok=bool(result['ok']),gt_ok=gt['ok'],matched=len(pairs)))
    (a.out/'per_image.json').write_text(json.dumps(results,allow_nan=False)+'\n')
    summary={}
    for arm in sorted({r['arm'] for r in results}):
        summary[arm]={}
        for variant in sorted({r['variant'] for r in results}):
            rr=[r for r in results if r['arm']==arm and r['variant']==variant]
            pa=float(np.mean([r['pa_error'] for r in rr]));fl=float(np.mean([r['fl_error'] for r in rr]))
            summary[arm][variant]=dict(images=len(rr),pa_error=pa,fl_error=fl,
                  partial_proxy=(pa/6+fl/12)/3,pred_failures=sum(not r['pred_ok'] for r in rr))
    (a.out/'summary.json').write_text(json.dumps(dict(seconds=time.monotonic()-begin,arms=summary,
         limitations='GT-assisted diagnostics, not deployable; conditional matching and proxy definitions apply'),indent=2)+'\n')
    print(json.dumps(dict(seconds=time.monotonic()-begin,arms=summary)),flush=True)


if __name__=='__main__':main()
