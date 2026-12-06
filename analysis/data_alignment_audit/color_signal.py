"""Describe RGB color differences at label pixels and matched shifted pixels."""
import csv,json,resource,sys,time
from pathlib import Path
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'experiments/preprocessing'))
from run import mask_array,sha256,MANIFEST_HASH
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv';assert sha256(manifest)==MANIFEST_HASH
rows=[];t=time.monotonic()
for r in csv.DictReader(manifest.open()):
 if r['kept']!='1' or r['split']!='validation':continue
 with Image.open(ROOT/r['image_path']) as im: rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR),dtype=np.int16)
 mask=mask_array(ROOT/r['mask_path'],(512,512))>0;mask[:8,:]=False;mask[-8:,:]=False;mask[:,:8]=False;mask[:,-8:]=False;y,x=np.nonzero(mask)
 a=rgb[y,x]; b=np.concatenate((rgb[y-4,x],rgb[y+4,x]))
 def stats(c):
  intensity=c.mean(axis=1);sat=c.max(axis=1)-c.min(axis=1)
  return float(intensity.mean()),float(sat.mean()),float((sat>=20).mean()),float((intensity>=250).mean()),float((c[:,0]-c[:,1]).mean())
 v=stats(a);w=stats(b);row=dict(task=r['task'],image_id=r['image_id'],group_id=r['group_id'])
 for name,arr in [('label',v),('shift_pm4',w)]:
  for key,value in zip(('brightness','saturation','fraction_color20','fraction_bright250','red_minus_green'),arr):row[name+'_'+key]=value
 rows.append(row)
with (OUT/'color_signal_per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
s={}
for task in ('apo','fasc'):
 q=[r for r in rows if r['task']==task];s[task]={'n':len(q)}
 for k in list(q[0])[3:]:s[task][k]=float(np.mean([r[k] for r in q]))
s['seconds']=time.monotonic()-t;s['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
(OUT/'color_signal_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
