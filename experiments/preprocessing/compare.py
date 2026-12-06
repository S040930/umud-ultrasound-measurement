"""Paired size comparison with a descriptive cluster bootstrap."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--manifest',required=True,type=Path);args=p.parse_args()
a=json.loads((args.baseline/'config.json').read_text());b=json.loads((args.candidate/'config.json').read_text())
for k in ('task','seed','epochs','batch_size','data_loader_workers','split','manifest_sha256','optimizer','validation','versions','script_sha256','gpu','cuda'):
 if a[k]!=b[k]: raise ValueError(f'Incompatible run configs: {k}')
if a['size'] not in run.SIZES or b['size'] not in run.SIZES or sum(a[k]!=b[k] for k in ('size','contrast','loss'))!=1: raise ValueError('Expected exactly one changed factor: size, contrast, or loss')
for d in (args.baseline,args.candidate):
 s=json.loads((d/'summary.json').read_text())
 if not s['completed'] or run.sha256(d/'best.pt')!=s['checkpoint_sha256']: raise ValueError('Incomplete run or changed checkpoint')
def read(d):
 rows=list(csv.DictReader((d/'validation_per_image.csv').open())); out={r['image_id']:r for r in rows}
 if len(rows)!=len(out): raise ValueError('Duplicate image ID')
 return out
x,y=read(args.baseline),read(args.candidate)
if a['split'] not in run.SPLIT_HASHES or run.sha256(args.manifest)!=run.SPLIT_HASHES[a['split']] or a['manifest_sha256']!=run.SPLIT_HASHES[a['split']]: raise ValueError('Unexpected manifest')
manifest_rows=list(csv.DictReader(args.manifest.open()))
manifest_ids={r['image_id']:r.get('component_id',r['group_id']) for r in manifest_rows if r['task']==a['task'] and r['kept']=='1' and r['split']=='validation'}
expected=({'apo':209,'fasc':418} if a['split']=='historical' else {'apo':210,'fasc':418})[a['task']]
if set(x)!=set(y) or set(x)!=set(manifest_ids) or len(x)!=expected: raise ValueError('Validation ID mismatch')
paired=[];clusters={}
for key in sorted(x):
 if x[key]['group_id']!=y[key]['group_id'] or x[key]['group_id']!=manifest_ids[key]: raise ValueError('Group ID mismatch')
 row={'image_id':key,'group_id':x[key]['group_id']}
 for m in ('dice','precision','recall'):
  row['baseline_'+m]=float(x[key][m]);row['candidate_'+m]=float(y[key][m]);row['delta_'+m]=row['candidate_'+m]-row['baseline_'+m]
 paired.append(row);clusters.setdefault(row['group_id'],[]).append(row['delta_dice'])
arrays=[np.asarray(v) for v in clusters.values()];rng=np.random.default_rng(42);bootstrap=[]
for _ in range(10000):
 chosen=rng.integers(0,len(arrays),len(arrays));bootstrap.append(sum(arrays[i].sum() for i in chosen)/sum(len(arrays[i]) for i in chosen))
summary={'task':a['task'],'baseline_size':a['size'],'candidate_size':b['size'],'baseline_contrast':a['contrast'],'candidate_contrast':b['contrast'],'baseline_loss':a['loss'],'candidate_loss':b['loss'],'seed':a['seed'],'n_images':len(paired),'n_groups':len(arrays),'candidate_minus_baseline_dice_mean':float(np.mean([r['delta_dice'] for r in paired])),
 'cluster_bootstrap_95_percentile':np.quantile(bootstrap,[.025,.975]).tolist(),
 'caveat':'Descriptive image-weighted group bootstrap; grouping approximates image similarity, not confirmed subject identity; excludes training randomness and validation selection.'}
args.output.mkdir(parents=True,exist_ok=False);run.write_csv(args.output/'paired.csv',paired);run.write_json(args.output/'summary.json',summary);print(json.dumps(summary,indent=2))
