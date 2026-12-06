"""Fixed-grid diagnostics; geometry values are proxies, never clinical truth."""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/two_model_geometry"))
from umud import geometry as G
from val_segment_gap import table, match, angdiff


def pixels(p,y):
    a=p>.5; b=y>.5; tp=(a&b).sum()
    d={'dice':float((2*tp+1)/(a.sum()+b.sum()+1)),
       'precision':float(tp/max(a.sum(),1)), 'recall':float(tp/max(b.sum(),1))}
    for name,src,dst in [('gt',b,a),('pred',a,b)]:
        dist=distance_transform_edt(~dst) if dst.any() else np.full(dst.shape,np.inf)
        for radius in (1,2): d[f'{name}_coverage_{radius}']=float((dist[src]<=radius).mean()) if src.any() else None
    return d


def geometry(apo,p,y):
    kw=dict(pa_at=.9,fl_mode='extend_centre',fl_factor=.9)
    pred=G.measure(apo,p,.09,.09,**kw); gt=G.measure(apo,y,.09,.09,**kw)
    out={'pa_error':abs(pred['pa_deg']-gt['pa_deg']), 'fl_error':abs(pred['fl_mm']-gt['fl_mm']),
         'pred_ok':bool(pred['ok']), 'gt_ok':bool(gt['ok']), 'no_segments':int(len(pred['segs'])==0)}
    curves=G.aponeuroses(apo,.09,.09)
    if curves is None:
        out.update(angle_error=None,detection=None,extra=None); return out
    g=table(apo,y,*curves); q=table(apo,p,*curves); m=match(g,q)
    out.update(angle_error=float(np.mean([angdiff(q[j,2],g[i,2]) for i,j in m.items()])) if m else None,
               detection=len(m)/len(g) if len(g) else None,extra=len(q)-len(m))
    return out


def development_candidate(baseline, candidate):
    """U1 checkpoint selection on a reused development set, not a deployment gate."""
    ids = [r['image_id'] for r in baseline]
    if len(ids) != 418 or len(set(ids)) != 418 or ids != [r['image_id'] for r in candidate]:
        raise ValueError('Selection requires identical ordered 418 unique validation IDs')
    if any(b['component_id'] != c['component_id'] or b['apo_sha256'] != c['apo_sha256']
           or b['gt_ok'] != c['gt_ok'] for b,c in zip(baseline,candidate)):
        raise ValueError('Selection requires shared components, APO maps and GT geometry')
    def mean(rows, key):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(values)) if values else None
    keys = ('pa_error','fl_error','dice','no_segments')
    summaries = {name:{k:mean(rows,k) for k in keys}
                 for name,rows in [('baseline',baseline),('candidate',candidate)]}
    # GT-defined common set retains missed predictions as zero detection / explicit failures.
    structural = [(b,c) for b,c in zip(baseline,candidate)
                  if b['gt_ok'] and b['detection'] is not None and c['detection'] is not None
                  and b['extra'] is not None and c['extra'] is not None]
    angles = [(b,c) for b,c in structural if b['angle_error'] is not None and c['angle_error'] is not None]
    for name,index,rows in [('baseline',0,baseline),('candidate',1,candidate)]:
        summaries[name].update(
            detection=mean([p[index] for p in structural], 'detection'),
            extra=mean([p[index] for p in structural], 'extra'),
            angle_error=mean([p[index] for p in angles], 'angle_error'),
            geometry_failures=sum(not r['pred_ok'] for r in rows),
            angle_missing=sum(r['gt_ok'] and r['angle_error'] is None for r in rows))
    b,c = summaries['baseline'],summaries['candidate']
    q = (c['pa_error']/6 + c['fl_error']/12)/3
    measurement = (c['pa_error'] <= b['pa_error'] and c['fl_error'] <= b['fl_error']
                   and (c['pa_error'] < b['pa_error'] or c['fl_error'] < b['fl_error']))
    structure = bool(structural and angles) and all([
        c['angle_error'] <= b['angle_error'] if angles else False,
        c['detection'] >= b['detection'] if structural else False,
        c['extra'] <= b['extra'] if structural else False,
        c['no_segments'] <= b['no_segments'],
        c['geometry_failures'] <= b['geometry_failures'],
        c['angle_missing'] <= b['angle_missing']])
    return dict(**summaries, partial_proxy=q, eligible=bool(measurement and structure),
                structure_count=len(structural), paired_angle_count=len(angles),
                gt_failures=sum(not r['gt_ok'] for r in candidate),
                limitations='Development checkpoint selection bias; proxy only; no deployment approval')


def compare(b,u):
    if [r['image_id'] for r in b]!=[r['image_id'] for r in u]: raise ValueError('Different validation IDs')
    if any(r['component_id']!=s['component_id'] or r['apo_sha256']!=s['apo_sha256'] for r,s in zip(b,u)):
        raise ValueError('Different components or APO maps')
    # Fallback-valued failures remain in the error denominator; report their flags.
    def avg(rows,k):
        v=[r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else None
    keys=('pa_error','fl_error','angle_error','detection','extra','no_segments','dice')
    means={arm:{k:avg(rr,k) for k in keys} for arm,rr in [('B0',b),('U0',u)]}
    delta=np.array([((s['pa_error']-r['pa_error'])/6+(s['fl_error']-r['fl_error'])/12)/3 for r,s in zip(b,u)])
    ids=sorted({r['component_id'] for r in b}); groups=[np.array([i for i,r in enumerate(b) if r['component_id']==g]) for g in ids]
    rng=np.random.default_rng(42); boot=[]
    for _ in range(10000): boot.append(float(delta[np.concatenate([groups[i] for i in rng.integers(0,len(ids),len(ids))])].mean()))
    ci=np.quantile(boot,[.025,.975]).tolist(); x,z=means['B0'],means['U0']
    complete=all(r['gt_ok'] and r['angle_error'] is not None and r['detection'] is not None for r in b+u)
    gates=[z['pa_error']<=x['pa_error'] and z['fl_error']<=x['fl_error'] and
           (x['pa_error']-z['pa_error']>=.1 or x['fl_error']-z['fl_error']>=.2),
           complete and z['angle_error']<x['angle_error'] and z['detection']>=x['detection'] and
           z['extra']<=x['extra'] and z['no_segments']<=x['no_segments'],ci[1]<0]
    return dict(means=means,delta_partial_proxy=float(delta.mean()),ci95=ci,gates=gates,
                decision='worth_replication' if all(gates) else 'retain_deployment',
                limitations='Single seed; reused development set; pretraining overlap not excluded; proxy, not official score',
                angle_counts={arm:sum(r['angle_error'] is not None for r in rr) for arm,rr in [('B0',b),('U0',u)]})
