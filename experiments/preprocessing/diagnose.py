"""Describe validation probability maps; threshold scan is exploratory only."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
cfg=json.loads((args.run/'config.json').read_text());summary=json.loads((args.run/'summary.json').read_text())
if not summary['completed'] or run.sha256(args.manifest)!=cfg['manifest_sha256'] or run.sha256(args.run/'best.pt')!=summary['checkpoint_sha256']:raise ValueError('Manifest or checkpoint mismatch')
if args.output.exists():raise FileExistsError(args.output)
rows=[r for r in csv.DictReader(args.manifest.open()) if r['task']==cfg['task'] and r['kept']=='1' and r['split']=='validation']
stored={r['image_id']:r for r in csv.DictReader((args.run/'validation_per_image.csv').open())}
if {r['image_id'] for r in rows}!=set(stored):raise ValueError('Validation IDs mismatch')
thresholds=[.1,.2,.3,.4,.5,.6,.7,.8,.9];out=[];panel=[]
for r in rows:
 prob=np.load(args.run/'probabilities'/(Path(r['image_id']).stem+'.npy'),allow_pickle=False).astype(np.float32)
 if prob.shape!=(512,512) or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:raise ValueError('Invalid probability')
 gt=run.mask_array(args.root/r['mask_path'],(512,512))>0;ys=int(gt.sum())
 for t in thresholds:
  pred=prob>t;tp=int((pred&gt).sum());ps=int(pred.sum())
  out.append(dict(image_id=r['image_id'],group_id=r.get('component_id',r['group_id']),threshold=t,dice=(2*tp+1)/(ps+ys+1),precision=tp/max(ps,1),recall=tp/max(ys,1),pred_pixels=ps,gt_pixels=ys))
 pred=prob>.5;tp=int((pred&gt).sum());d=(2*tp+1)/(int(pred.sum())+ys+1)
 panel.append((d,r,abs(d-float(stored[r['image_id']]['dice']))))
args.output.mkdir(parents=True,exist_ok=False);run.write_csv(args.output/'threshold_per_image.csv',out)
sweep=[]
for t in thresholds:
 q=[r for r in out if r['threshold']==t];groups=defaultdict(list)
 for r in q:groups[r['group_id']].append(r)
 row=dict(threshold=t)
 for m in ('dice','precision','recall'):
  row['image_'+m]=float(np.mean([r[m] for r in q]));row['group_'+m]=float(np.mean([np.mean([r[m] for r in g]) for g in groups.values()]))
 sweep.append(row)
run.write_csv(args.output/'threshold_summary.csv',sweep)
rank=sorted(panel,key=lambda x:x[0]);chosen=rank[:3]+rank[len(rank)//2-1:len(rank)//2+2]+rank[-3:]
canvas=Image.new('RGB',(768,9*280),'white');draw=ImageDraw.Draw(canvas)
for i,(d,r,_) in enumerate(chosen):
 a=run.image_array(args.root/r['image_path'],(512,512));gt=run.mask_array(args.root/r['mask_path'],(512,512))>0;pred=np.load(args.run/'probabilities'/(Path(r['image_id']).stem+'.npy'))>.5
 gray=np.uint8(a*255);rgb=np.repeat(gray[...,None],3,-1);overlay=rgb.copy();overlay[pred&~gt]=[255,30,30];overlay[gt&~pred]=[30,255,30];overlay[pred&gt]=[255,255,0]
 canvas.paste(Image.fromarray(rgb).resize((256,256)),(0,i*280+20));canvas.paste(Image.fromarray(overlay).resize((256,256)),(264,i*280+20));draw.text((0,i*280+3),f"{r['image_id']} Dice={d:.3f}  red=FP green=FN yellow=TP",fill='black')
canvas.crop((0,0,520,9*280)).save(args.output/'validation_panels.jpg',quality=90)
run.write_json(args.output/'metadata.json',dict(task=cfg['task'],size=cfg['size'],n=len(rows),checkpoint_sha256=summary['checkpoint_sha256'],
 max_abs_quantization_dice_delta=max(x[2] for x in panel),threshold_scan='Exploratory on validation only, not an unbiased tuned result',
 probabilities='float16 quantized; official stored metrics are FP32'))
print(json.dumps({'task':cfg['task'],'size':cfg['size'],'n':len(rows),'at_05':next(x for x in sweep if x['threshold']==.5),'max_quantization_delta':max(x[2] for x in panel)},indent=2))
