"""Summarize paired stage records; bootstrap components, not individual frames."""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    a=parser.parse_args();d=a.directory
    groups={}
    with (d/'per_image.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['arm']!='label_oracle' and r['route']=='canonical_probability':
                groups.setdefault(r['arm'],[]).append(r)
    guard={}
    for arm,rr in groups.items():
        changes=[];errors=[]
        for r in rr:
            fl=r['measured_fl']
            if r['fl_sine_fallback']:
                segments=np.asarray(r['segments'],dtype=float)
                order=np.argsort(segments[:,5]);weights=np.cumsum(segments[order,3])
                median=float(segments[order[np.searchsorted(weights,weights[-1]/2)],5])
                mt=fl/.9*np.sin(np.radians(max(r['measured_pa'],3.)))
                fl=float(mt/np.sin(np.radians(max(median,3.)))*.9)
                changes.append(dict(image_id=r['image_id'],actual=r['measured_fl'],guarded=fl,
                                    median_pa=median,actual_pa=r['measured_pa']))
            errors.append(abs(fl-r['reference_fl']))
        pa=float(np.mean([r['pa_error'] for r in rr]));fl=float(np.mean(errors))
        guard[arm]=dict(pa_error=pa,fl_error=fl,partial_proxy=(pa/6+fl/12)/3,
                        changed=len(changes),changes=changes)
    (d/'sine_guard_diagnostic.json').write_text(json.dumps(dict(arms=guard,
         limitations='Independent formula reconstruction; post-hoc development diagnostic; no leaderboard validation'),indent=2)+'\n')
    reference=groups['B0_e40']
    ids=[r['image_id'] for r in reference]
    components,code=np.unique([r['component_id'] for r in reference],return_inverse=True)
    counts=np.bincount(code)
    rng=np.random.default_rng(42)
    draws=rng.integers(0,len(components),size=(10000,len(components)))
    def error_array(arm,guarded):
        rr=groups[arm]
        if [r['image_id'] for r in rr]!=ids:raise ValueError('Unpaired IDs')
        replacement={r['image_id']:r['guarded'] for r in guard[arm]['changes']} if guarded else {}
        return np.array([(r['pa_error']/6+abs(replacement.get(r['image_id'],r['measured_fl'])-r['reference_fl'])/12)/3 for r in rr])
    result={}
    for arm in ('U1_e14','U1_e22','U1_e40'):
        result[arm]={}
        for name,guarded,guard_baseline in [('raw_vs_raw',False,False),
                                          ('guard_vs_raw',True,False),('guard_vs_guard',True,True)]:
            delta=error_array(arm,guarded)-error_array('B0_e40',guard_baseline)
            sums=np.bincount(code,weights=delta)
            boot=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
            result[arm][name]=dict(delta_partial_proxy=float(delta.mean()),
                                  component_ci95=np.quantile(boot,[.025,.975]).tolist())
        rr=groups[arm]
        # Partition by U1's executed FL branch. Baseline error is evaluated on exactly the same IDs.
        branches={}
        for name,predicate in [('constant',lambda r:not r['pred_ok']),
                               ('sine',lambda r:r['fl_sine_fallback']),
                               ('intersection',lambda r:r['pred_ok'] and not r['fl_sine_fallback'])]:
            index=[i for i,r in enumerate(rr) if predicate(r)]
            branches[name]=dict(images=len(index),delta_fl_mae_contribution=
                float(sum(rr[i]['fl_error']-reference[i]['fl_error'] for i in index)/len(rr)))
        delta=[dict(image_id=r['image_id'],delta_fl=r['fl_error']-b['fl_error'],
                    delta_pa=r['pa_error']-b['pa_error'],delta_dice=r['dice']-b['dice'])
               for r,b in zip(rr,reference)]
        result[arm].update(branches=branches,
             images_dice_improved=sum(r['delta_dice']>0 for r in delta),
             images_dice_improved_fl_worse=sum(r['delta_dice']>0 and r['delta_fl']>0 for r in delta),
             top_fl_regressions=sorted(delta,key=lambda r:r['delta_fl'],reverse=True)[:20])
    (d/'paired_summary.json').write_text(json.dumps(dict(comparisons=result,components=len(components),
         bootstrap_samples=10000,seed=42,
         limitations='Post-hoc development analysis; CI excludes training and checkpoint/guard selection uncertainty; not independent evidence of leaderboard gain'),indent=2)+'\n')
    print(json.dumps({arm:result[arm]['guard_vs_guard'] for arm in result},indent=2))


if __name__=='__main__':main()
