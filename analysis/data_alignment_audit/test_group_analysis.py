"""Apply the reference notebook's test layout and 16x16 dHash grouping."""
import csv,json,resource,time
from pathlib import Path
from collections import defaultdict,Counter
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent;td=ROOT/'umud-dataset/test_images_v2/test_set_v2'
paths=sorted(p for p in td.iterdir() if p.suffix.lower() in ('.png','.tif','.tiff'));assert len(paths)==309
t=time.monotonic(); hashes=[]; layout=[]; dimensions=[]
for p in paths:
 g=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
 if g is None:raise FileNotFoundError(p)
 h,w=g.shape;dimensions.append((w,h))
 if p.suffix.lower()=='.png': category='lumify_proxy'
 elif (w,h) in ((1088,644),(1200,800)):
  side=float(np.median(g[100:h-20,90:140]));category='telemed_proxy' if 35<side<80 else 'siemens_proxy'
 else:category='crop_proxy'
 layout.append(category)
 im=cv2.resize(g,(17,16),interpolation=cv2.INTER_AREA).astype(np.int16);hashes.append((im[:,1:]>im[:,:-1]).ravel())
hashes=np.asarray(hashes,dtype=np.uint8);parent=list(range(len(paths)))
def find(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
for i in range(len(paths)):
 for j in np.flatnonzero((hashes[i+1:]!=hashes[i]).sum(1)<=12)+i+1:parent[find(int(j))]=find(i)
components=[find(i) for i in range(len(paths))]; sizes=Counter(components)
scores={(r['test_id'],r['task'],r['split']):r for r in csv.DictReader((OUT/'test_nearest_train.csv').open())}
rows=[]
for p,comp,lay,(w,h) in zip(paths,components,layout,dimensions):
 row={'test_id':p.name,'group_id':f'test_dhash_{comp:03d}','group_size':sizes[comp],'layout_proxy':lay,'width':w,'height':h}
 for task in ('apo','fasc'):
  for split in ('historical','similarity090'):
   row[f'{task}_{split}_similarity']=float(scores[(p.name,task,split)]['similarity'])
 rows.append(row)
with (OUT/'test_groups_nearest.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={'images':len(rows),'approx_groups':len(sizes),'group_size_distribution':dict(Counter(sizes.values())),
         'layout_image_counts':dict(Counter(layout)),'layout_group_counts':{},'by_layout':{}}
for lay in sorted(set(layout)):
 r=[x for x in rows if x['layout_proxy']==lay];groups=defaultdict(list)
 for x in r:groups[x['group_id']].append(x)
 summary['layout_group_counts'][lay]=len(groups)
 summary['by_layout'][lay]={'n_images':len(r),'n_groups':len(groups)}
 for task in ('apo','fasc'):
  key=task+'_historical_similarity';summary['by_layout'][lay][key+'_image_median']=float(np.median([x[key] for x in r]));summary['by_layout'][lay][key+'_group_mean']=float(np.mean([np.mean([x[key] for x in g]) for g in groups.values()]))
summary['seconds']=time.monotonic()-t;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
(OUT/'test_groups_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
