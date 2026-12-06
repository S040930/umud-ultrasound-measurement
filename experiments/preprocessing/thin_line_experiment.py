"""Exploratory validation of train-selected vertical local-max suppression."""
import argparse,csv,json,random,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--run',required=True,type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
cfg=json.loads((args.run/'config.json').read_text());summary=json.loads((args.run/'summary.json').read_text())
if cfg['task']!='fasc' or not summary['completed'] or run.sha256(args.manifest)!=cfg['manifest_sha256'] or run.sha256(args.run/'best.pt')!=summary['checkpoint_sha256']:raise ValueError('Task, manifest, or checkpoint mismatch')
if not torch.cuda.is_available():raise RuntimeError('CUDA required')
if args.output.exists():raise FileExistsError(args.output)
rows=list(csv.DictReader(args.manifest.open()));subsets={k:[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']==k] for k in ('train','validation')}
if [len(subsets[k]) for k in ('train','validation')]!=[1673,418]:raise ValueError('Unexpected sample counts')
# All candidates are declared before validation; no parameter chosen on validation.
options=[(t,r) for t in (.3,.5,.7) for r in (0,1,2)];baseline=options.index((.5,0))
torch.set_num_threads(4);device=torch.device('cuda:0');start=time.perf_counter();model=smp.Unet('resnet34',encoder_weights=None,in_channels=1,classes=1)
ck=torch.load(args.run/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict'],strict=True);model.to(device).eval()
results={}
for split in ('train','validation'):
 dataset=run.Masks(subsets[split],args.root,run.SIZES[cfg['size']],False)
 loader=DataLoader(dataset,batch_size=2,shuffle=False,num_workers=4,pin_memory=True,persistent_workers=True)
 entries=[];idx=0
 with torch.inference_mode():
  for x,y in loader:
   pmap=run.evaluation_probabilities(model(x.to(device,non_blocking=True)));truth=y.to(device,non_blocking=True)>0;ys=truth.sum((1,2,3));batch=[]
   for threshold,radius in options:
    pred=pmap>threshold
    if radius:
     peak=F.max_pool2d(pmap,kernel_size=(2*radius+1,1),stride=1,padding=(radius,0));pred=pred&(pmap==peak)
    tp=(pred&truth).sum((1,2,3));ps=pred.sum((1,2,3));d=(2*tp+1)/(ps+ys+1);precision=tp/ps.clamp_min(1);recall=tp/ys.clamp_min(1)
    batch.append(torch.stack((d,precision,recall),dim=1))
   batch=torch.stack(batch,dim=1).cpu().numpy()
   for z in batch:
    rec=subsets[split][idx];idx+=1;entries.append((rec,z))
  if idx!=len(dataset):raise RuntimeError('Loader length mismatch')
 results[split]=entries
 if split=='train':
  groups=defaultdict(list)
  for r,z in entries:groups[r.get('component_id',r['group_id'])].append(z[:,0])
  group_means=np.stack([np.mean(v,axis=0) for v in groups.values()]).mean(axis=0);selected=int(np.argmax(group_means))
  print('train selected',options[selected],'group Dice',float(group_means[selected]),flush=True)
 del loader
out=[]
for split in ('train','validation'):
 for r,z in results[split]:
  for name,k in [('baseline',baseline),('train_selected',selected)]:
   d,precision,recall=map(float,z[k]);out.append(dict(split=split,image_id=r['image_id'],group_id=r.get('component_id',r['group_id']),variant=name,
      threshold=options[k][0],radius=options[k][1],dice=d,precision=precision,recall=recall))
args.output.mkdir(parents=True,exist_ok=False);run.write_csv(args.output/'per_image.csv',out)
report={}
for variant in ('baseline','train_selected'):
 q=[r for r in out if r['split']=='validation' and r['variant']==variant];groups=defaultdict(list)
 for r in q:groups[r['group_id']].append(r)
 report[variant]={'threshold':q[0]['threshold'],'radius':q[0]['radius'],'n':len(q),'n_groups':len(groups),
  'image_mean':{m:float(np.mean([r[m] for r in q])) for m in ('dice','precision','recall')},
  'group_mean':{m:float(np.mean([np.mean([r[m] for r in v]) for v in groups.values()])) for m in ('dice','precision','recall')}}
report['metadata']={'size':cfg['size'],'manifest_sha256':cfg['manifest_sha256'],'checkpoint_sha256':summary['checkpoint_sha256'],
 'selection':'train component mean Dice only','candidate_options':options,'seconds':time.perf_counter()-start,
 'caveat':'model checkpoint was selected on this validation fold; results are exploratory, not untouched test performance'}
run.write_json(args.output/'summary.json',report);print(json.dumps(report,indent=2))
