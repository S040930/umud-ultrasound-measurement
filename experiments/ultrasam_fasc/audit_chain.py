"""Stream a stage audit of the existing geometry; never train or change deployment.

Requires saved probability maps for model-specific conclusions. Without them, the
label round-trip is a pipeline stress test, not an explanation of U1's errors.
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import hashlib
import json
import resource
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from evaluation import G
from val_segment_gap import match, angdiff


def label(path, hw):
    with Image.open(path) as im:
        big=im.height>hw[0] or im.width>hw[1]
        a=np.asarray(im.convert('L').resize((hw[1],hw[0]),
                     Image.Resampling.BOX if big else Image.Resampling.NEAREST))
    return (a>(0 if big else 127)).astype(np.float32)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def trace(p, curves, mx=.09, my=.09):
    """Count every rejection; use the real measure() for PA/FL and fallback behavior."""
    mask=(p>.5).astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    counts=dict(foreground=int(mask.sum()),components=n-1,small=0,short=0,nonlinear=0,
                raw_segments=0,outside_roi=0,pa_rejected=0,kept_segments=0,
                invalid_fl=0,fl_outside_span=0)
    raw=[]
    for i in range(1,n):
        if stats[i,4]<6: counts['small']+=1; continue
        left,top,width,height=stats[i,:4]
        ys,xs=np.nonzero(lab[top:top+height,left:left+width]==i)
        ys=ys+top;xs=xs+left
        points=np.stack([xs*mx,ys*my],1); centre=points.mean(0)
        _,s,vt=np.linalg.svd(points-centre,full_matrices=False)
        proj=(points-centre)@vt[0]; length=float(np.ptp(proj))
        # These two rejection counts are sequential, not overlapping.
        if length<4.: counts['short']+=1; continue
        if s[0]<3*(s[1]+1e-6): counts['nonlinear']+=1; continue
        angle=float((np.degrees(np.arctan2(vt[0,1],vt[0,0]))+90)%180-90)
        raw.append((float(centre[0]),float(centre[1]),angle,length))
    counts['raw_segments']=len(raw)
    segments=[]
    if curves is not None:
        sup,deep=curves
        for cx,cy,angle,length in raw:
            ys,yd=np.polyval(sup['fit']['c'],cx),np.polyval(deep['fit']['c'],cx)
            if not ys-2<cy<yd+2: counts['outside_roi']+=1;continue
            pa=abs((angle-G._slope_deg(deep['fit']['c'],np.clip(cx,deep['lo'],deep['hi']))+90)%180-90)
            if not 2<pa<60: counts['pa_rejected']+=1;continue
            p1=G._intersect(cx,cy,angle,sup['fit']['c'])
            p2=G._intersect(cx,cy,angle,deep['fit']['c'])
            fl=float(np.linalg.norm(p1-p2)) if p1 is not None and p2 is not None else None
            good=fl is not None and np.isfinite(fl) and 10<fl<300
            if not good: counts['invalid_fl']+=1
            if p1 is not None and p2 is not None and (
                    not sup['lo']<=p1[0]<=sup['hi'] or not deep['lo']<=p2[0]<=deep['hi']):
                counts['fl_outside_span']+=1
            segments.append([cx,cy,angle,length,float((cy-ys)/max(yd-ys,1e-6)),float(pa),fl])
    counts['kept_segments']=len(segments)
    # Fixed canonical APO fits isolate the FASC path across grids.
    with patch.object(G,'aponeuroses',return_value=curves), patch.object(G,'fascicle_segments',return_value=raw):
        measurement=G.measure(np.zeros((1,1)),p,mx,my,pa_at=.9,fl_mode='extend_centre',fl_factor=.9)
    S=measurement['segs']
    fit_used=len(S)>=5 and np.ptp(S[:,0])>=.2
    counts.update(pa_fit_used=bool(fit_used),
                  pa_fit_extrapolates=bool(fit_used and not S[:,0].min()<=.9<=S[:,0].max()),
                  fl_sine_fallback=bool(len(S) and not np.any(np.isfinite(S[:,3])&(S[:,3]>10)&(S[:,3]<300))))
    selected=None
    if len(S):
        good=np.flatnonzero(np.isfinite(S[:,3])&(S[:,3]>10)&(S[:,3]<300))
        if len(good):
            order=good[np.argsort(S[good,3])]
            weights=np.cumsum(S[order,2])
            selected=int(order[np.searchsorted(weights,weights[-1]/2)])
    return dict(counts=counts,pa=float(measurement['pa_deg']),fl=float(measurement['fl_mm']),
                ok=bool(measurement['ok']),segments=segments,selected_fl_index=selected)


def compare_trace(t, gt):
    g=np.asarray(gt['segments'],dtype=float).reshape(-1,7);p=np.asarray(t['segments'],dtype=float).reshape(-1,7)
    matches=match(g,p)
    return dict(pa_error=abs(t['pa']-gt['pa']),fl_error=abs(t['fl']-gt['fl']),
                gt_ok=gt['ok'],pred_ok=t['ok'],
                detection=len(matches)/len(g) if len(g) else None,
                extra=len(p)-len(matches),
                selected_fl_matched=(t['selected_fl_index'] in matches.values()) if t['selected_fl_index'] is not None and len(g) else None,
                angle_error=float(np.mean([angdiff(p[j,2],g[i,2]) for i,j in matches.items()])) if matches else None)


def find_map(folder, image_id):
    for name in (image_id+'.npy',Path(image_id).stem+'.npy',image_id+'.npz'):
        path=folder/name
        if path.exists(): return path
    raise FileNotFoundError(f'Missing map for {image_id} in {folder}')


def load_map(path, key):
    if path.suffix=='.npz':
        with np.load(path) as z: p=z[key].astype(np.float32)
    else: p=np.load(path).astype(np.float32)
    if p.ndim!=2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError(f'Invalid probability map {path}')
    return p


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--apo-maps',type=Path,required=True)
    ap.add_argument('--probabilities',action='append',default=[],help='NAME=DIRECTORY; saved .npy or apo/fasc .npz')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1);begin=time.monotonic()
    manifest=a.root/'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
    if sha(manifest)!='4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4':
        raise ValueError('Unexpected manifest')
    with manifest.open() as f:
        rows=[r for r in csv.DictReader(f) if r['task']=='fasc' and r['kept']=='1' and r['split']=='validation']
    if len(rows)!=418: raise ValueError('Expected 418 validation rows')
    arms=[item.split('=',1) for item in a.probabilities]
    if any(len(item)!=2 for item in arms) or len({x[0] for x in arms})!=len(arms):
        raise ValueError('Use unique NAME=DIRECTORY arguments')
    # No full dataset/features in RAM; just scalar records for summaries.
    records=[]
    with (a.out/'per_image.jsonl').open('w') as output:
        for index,r in enumerate(rows,1):
            name=r['image_id']; apo_path=find_map(a.apo_maps,name)
            apo=load_map(apo_path,'apo')
            curves=G.aponeuroses(cv2.resize(apo,(512,512)),.09,.09)
            y=label(a.root/r['mask_path'],(512,512))
            gt=trace(y,curves)
            # Ground-truth oracle checks whether a perfect native training mask survives.
            inputs=[('label_oracle',label(a.root/r['mask_path'],(512,768)),sha(a.root/r['mask_path']))]
            for arm,folder in arms:
                path=find_map(Path(folder),name)
                inputs.append((arm,load_map(path,'fasc'),sha(path)))
            for arm,p,digest in inputs:
                native_hw=p.shape
                trace_cache={}
                routes={'canonical_probability':(cv2.resize(p,(512,512)),.09,.09),
                        'binary_before_resize':(cv2.resize((p>.5).astype(np.float32),(512,512),interpolation=cv2.INTER_NEAREST),.09,.09),
                        'native_fixed_apo':(p,.09*512/native_hw[1],.09*512/native_hw[0])}
                for route,(q,mx,my) in routes.items():
                    cache_key=(q.shape,mx,my,hashlib.sha256((q>.5).tobytes()).digest())
                    if cache_key not in trace_cache: trace_cache[cache_key]=trace(q,curves,mx,my)
                    t=trace_cache[cache_key]
                    binary=q>.5
                    mapped_label=label(a.root/r['mask_path'],q.shape)
                    tp=np.sum(binary & (mapped_label>.5))
                    row=dict(image_id=name,component_id=r['component_id'],arm=arm,route=route,
                             source_shape=list(native_hw),probability_sha256=digest,apo_sha256=sha(apo_path),
                             dice=float((2*tp+1)/(binary.sum()+mapped_label.sum()+1)),
                             measured_pa=t['pa'],measured_fl=t['fl'],reference_pa=gt['pa'],reference_fl=gt['fl'],
                             **compare_trace(t,gt),**t['counts'])
                    # Keep segment details on disk for per-image investigation, not in memory.
                    output.write(json.dumps(dict(**row,segments=t['segments'],selected_fl_index=t['selected_fl_index']),allow_nan=False)+'\n')
                    records.append(row)
            if index%50==0: print(json.dumps(dict(images=index,seconds=time.monotonic()-begin)),flush=True)
    summary={}
    for arm in ['label_oracle']+[item[0] for item in arms]:
        summary[arm]={}
        for route in ('canonical_probability','binary_before_resize','native_fixed_apo'):
            rr=[r for r in records if r['arm']==arm and r['route']==route]
            def mean(k):
                values=[r[k] for r in rr if r[k] is not None]
                return float(np.mean(values)) if values else None
            numeric=[k for k,v in rr[0].items() if isinstance(v,(int,float)) or v is None]
            result={k:mean(k) for k in numeric}
            result.update(images=len(rr),gt_failures=sum(not r['gt_ok'] for r in rr),
                          pred_failures=sum(not r['pred_ok'] for r in rr),
                          partial_proxy=(mean('pa_error')/6+mean('fl_error')/12)/3)
            # Separate failed predictions from valid measurements; all rows still reported.
            for group,predicate in [('both_valid',lambda r:r['gt_ok'] and r['pred_ok']),
                                    ('pred_failed_gt_valid',lambda r:r['gt_ok'] and not r['pred_ok']),
                                    ('gt_failed',lambda r:not r['gt_ok'])]:
                subset=[r for r in rr if predicate(r)]
                result[group]=dict(count=len(subset),
                    total_pa_error=float(sum(r['pa_error'] for r in subset)),
                    total_fl_error=float(sum(r['fl_error'] for r in subset)))
            for key in ('pa_error','fl_error'):
                ordered=sorted(rr,key=lambda r:r[key],reverse=True)
                result['top20_'+key]=[dict(image_id=r['image_id'],error=r[key]) for r in ordered[:20]]
                total=sum(r[key] for r in rr)
                result['top20_'+key+'_share']=sum(r[key] for r in ordered[:20])/total if total else 0.
            summary[arm][route]=result
    metadata=dict(seconds=time.monotonic()-begin,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  platform_rss_units='bytes on macOS; KiB on Linux',manifest_sha256=sha(manifest),
                  geometry_sha256=sha(Path(G.__file__)),apo_maps=str(a.apo_maps),
                  limitations='Diagnostic only; fixed canonical APO fits; native physical-grid sampling differs; historical maps are not U1; no retraining or deployment change')
    (a.out/'summary.json').write_text(json.dumps(dict(metadata=metadata,arms=summary),indent=2,allow_nan=False)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__': main()
