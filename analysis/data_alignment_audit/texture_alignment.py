"""Exploratory validation-mask/texture alignment; image pairs streamed, no learning."""
import csv,json,resource,sys,time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'experiments/preprocessing'))
from run import image_array,mask_array,sha256,MANIFEST_HASH
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
assert sha256(manifest)==MANIFEST_HASH
SHIFTS=range(-8,9); t0=time.monotonic();result=[];curves=[]
for row in csv.DictReader(manifest.open()):
 if row['kept']!='1' or row['split']!='validation': continue
 im=image_array(ROOT/row['image_path'],(512,512))
 target=mask_array(ROOT/row['mask_path'],(512,512))>0
 # Restrict pixels before all shifts to hold the denominator and source points fixed.
 target[:8,:]=False;target[-8:,:]=False;target[:,:8]=False;target[:,-8:]=False
 yy,xx=np.nonzero(target)
 if not len(xx):raise ValueError(f'No interior label pixels: {row["image_id"]}')
 residual=im-cv2.GaussianBlur(im,(0,0),3.0,borderType=cv2.BORDER_REFLECT_101)
 scores={'horizontal':[float(residual[yy,xx+s].mean()) for s in SHIFTS],
         'vertical':[float(residual[yy+s,xx].mean()) for s in SHIFTS]}
 z=dict(task=row['task'],image_id=row['image_id'],group_id=row['group_id'],pixels=len(xx),
        residual_std=float(residual.std()),center=float(scores['vertical'][8]))
 for axis,values in scores.items():
  for s,v in zip(SHIFTS,values):z[f'{axis}_{s:+d}']=v
  z[axis+'_best_shift']=int(np.argmax(values)-8)
  z[axis+'_center_minus_four']=float(values[8]-(values[4]+values[12])/2)
 result.append(z)
for task in ('apo','fasc'):
 rows=[r for r in result if r['task']==task]
 for axis in ('horizontal','vertical'):
  for s in SHIFTS:
   name=f'{axis}_{s:+d}';group=defaultdict(list)
   for r in rows:group[r['group_id']].append(r[name])
   curves.append(dict(task=task,axis=axis,shift=s,image_mean=float(np.mean([r[name] for r in rows])),
      group_mean=float(np.mean([np.mean(v) for v in group.values()])),n_images=len(rows),n_groups=len(group)))
for filename,rows in [('texture_alignment_per_image.csv',result),('texture_alignment_curves.csv',curves)]:
 with (OUT/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={}
for task in ('apo','fasc'):
 a=[r for r in result if r['task']==task]; summary[task]={}
 for axis in ('horizontal','vertical'):
  d=np.array([r[axis+'_center_minus_four'] for r in a]);shifts=np.array([r[axis+'_best_shift'] for r in a]);g=defaultdict(list)
  for row in a:g[row['group_id']].append(row[axis+'_center_minus_four'])
  summary[task][axis]={'n':len(a),'center_minus_mean_pm4':float(d.mean()),'median':float(np.median(d)),
   'positive_fraction':float((d>0).mean()),'group_mean_delta':float(np.mean([np.mean(v) for v in g.values()])),
   'n_groups':len(g),'best_shift_median':float(np.median(shifts)),'best_shift_distribution':{str(i):int((shifts==i).sum()) for i in SHIFTS}}
summary['seconds']=time.monotonic()-t0;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
summary['versions']={'numpy':np.__version__,'opencv':cv2.__version__}
(OUT/'texture_alignment_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
