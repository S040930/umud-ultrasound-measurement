"""Validation-label coordinate-grid sensitivity; one image/mask pair at a time."""
import csv,json,resource,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'experiments/preprocessing'))
from run import mask_array, sha256, MANIFEST_HASH
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
assert sha256(manifest)==MANIFEST_HASH
torch.set_num_threads(2)
# Network canvas (width,height); fit chooses padding based on the IMAGE's aspect,
# not on the unrelated original label-file dimensions.
OPTIONS={'wide384x576':(576,384,False),'wide512x768':(768,512,False),
         'square768':(768,768,False),'fit512':(512,512,True),'fit768':(768,768,True)}
t0=time.monotonic();results=[]
for row in csv.DictReader(manifest.open()):
 if row['kept']!='1' or row['split']!='validation':continue
 with Image.open(ROOT/row['image_path']) as im: iw,ih=im.size
 path=ROOT/row['mask_path'];reference=mask_array(path,(512,512))>0
 for name,(w,h,fit) in OPTIONS.items():
  if fit:
   scale=min(w/iw,h/ih); cw=max(1,min(w,round(iw*scale))); ch=max(1,min(h,round(ih*scale)))
  else: cw,ch=w,h
  # The proposed label mapping assumes normalized-coordinate image/mask alignment.
  mask=mask_array(path,(cw,ch));
  p=F.interpolate(torch.from_numpy(mask)[None,None],size=(512,512),mode='bilinear',align_corners=False)[0,0].numpy()>.5
  tp=int((reference&p).sum()); a=int(reference.sum()); b=int(p.sum())
  results.append(dict(task=row['task'],image_id=row['image_id'],group_id=row['group_id'],option=name,content_width=cw,content_height=ch,
                      dice=(2*tp+1)/(a+b+1),reference_pixels=a,mapped_pixels=b,
                      lost_fraction=(a-tp)/max(a,1),added_fraction=(b-tp)/max(b,1)))
with (OUT/'grid_options_per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
summary={}
for task in ('apo','fasc'):
 summary[task]={}
 for option in OPTIONS:
  q=[r for r in results if r['task']==task and r['option']==option]
  arr=np.array([r['dice'] for r in q]);lost=np.array([r['lost_fraction'] for r in q]);added=np.array([r['added_fraction'] for r in q]);
  summary[task][option]={'n':len(q),'dice_mean':float(arr.mean()),'dice_p10':float(np.quantile(arr,.1)),
   'lost_fraction_mean':float(lost.mean()),'added_fraction_mean':float(added.mean())}
summary['seconds']=time.monotonic()-t0;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
(OUT/'grid_options_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
