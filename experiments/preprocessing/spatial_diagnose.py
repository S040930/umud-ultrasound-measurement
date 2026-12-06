"""Describe near/far prediction errors; proximity is not clinical correctness."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageFilter
import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
cfg=json.loads((args.run/'config.json').read_text());summary=json.loads((args.run/'summary.json').read_text())
if not summary['completed'] or run.sha256(args.manifest)!=cfg['manifest_sha256'] or run.sha256(args.run/'best.pt')!=summary['checkpoint_sha256']:raise ValueError('Manifest or checkpoint mismatch')
if args.output.exists():raise FileExistsError(args.output)
rows=[r for r in csv.DictReader(args.manifest.open()) if r['task']==cfg['task'] and r['kept']=='1' and r['split']=='validation']
expected={r['image_id'] for r in csv.DictReader((args.run/'validation_per_image.csv').open())}
if {r['image_id'] for r in rows}!=expected:raise ValueError('Validation ID mismatch')
out=[]
for r in rows:
 pmap=np.load(args.run/'probabilities'/(Path(r['image_id']).stem+'.npy'),allow_pickle=False)
 if pmap.shape!=(512,512) or not np.isfinite(pmap).all():raise ValueError('Invalid probability')
 pred=pmap>.5;gt=run.mask_array(args.root/r['mask_path'],(512,512))>0;tp=int((pred&gt).sum());fp=int((pred&~gt).sum());fn=int((~pred&gt).sum())
 row=dict(image_id=r['image_id'],group_id=r.get('component_id',r['group_id']),tp=tp,fp=fp,fn=fn)
 for radius in (1,2,4):
  dilation_gt=np.asarray(Image.fromarray(np.uint8(gt)*255).filter(ImageFilter.MaxFilter(2*radius+1)))>0
  dilation_pr=np.asarray(Image.fromarray(np.uint8(pred)*255).filter(ImageFilter.MaxFilter(2*radius+1)))>0
  row[f'fp_near_{radius}']=int((pred&~gt&dilation_gt).sum());row[f'fn_near_{radius}']=int((gt&~pred&dilation_pr).sum())
 out.append(row)
args.output.mkdir(parents=True,exist_ok=False);run.write_csv(args.output/'spatial_per_image.csv',out)
s={key:sum(r[key] for r in out) for key in ('tp','fp','fn')}
for radius in (1,2,4):
 for category in ('fp','fn'):
  total=sum(r[f'{category}_near_{radius}'] for r in out);s[f'{category}_within_{radius}_pixels']=total;s[f'{category}_within_{radius}_fraction']=total/max(s[category],1)
run.write_json(args.output/'summary.json',dict(task=cfg['task'],size=cfg['size'],n=len(out),pooled_pixels=s,metric='Chebyshev pixel radius on common 512 grid; no change to official Dice',probabilities='float16; reported counts may differ slightly from stored FP32 metrics'))
print(json.dumps(s,indent=2))
