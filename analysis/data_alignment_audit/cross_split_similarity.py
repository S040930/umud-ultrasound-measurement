"""Exploratory thumbnail similarity for split audit, not identity verification."""
import csv,json,resource,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='f377a371701cc0af546e59eebfdc1317af031f4080efbe2425a21523a26efc08'
rows=[r for r in csv.DictReader(manifest.open()) if r['kept']=='1' and r['split'] in ('train','validation')]
t=time.monotonic();feat=[]
for r in rows:
 with Image.open(ROOT/r['image_path']) as im:
  im=im.convert('L').resize((160,160),Image.Resampling.BILINEAR)
  a=np.asarray(im,dtype=np.float32)[16:144,16:144]
  # Pixel-centered local texture; reduces homogeneous background and scanner chrome.
  a=a-cv2.GaussianBlur(a,(0,0),2.0)
  a=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA);a-=a.mean()
  v=a.flatten();norm=np.linalg.norm(v);feat.append(v/max(norm,1e-8))
features=np.stack(feat);records=[]
# A second similarity graph is exploratory: joining highly correlated images
# does not establish video/patient identity. Stream pairwise blocks.
candidate_path=OUT/'proposed_similarity_split_090_v2.csv'
candidate={(r['task'],r['image_id']):r['split'] for r in csv.DictReader(candidate_path.open())} if candidate_path.exists() else None
if candidate is not None and set(candidate)!={(r['task'],r['image_id']) for r in rows}: raise ValueError('Stale candidate split')
thresholds=(.85,.90,.95); candidate_cross={t:0 for t in thresholds}; groups=sorted({r['group_id'] for r in rows}); index={g:i for i,g in enumerate(groups)}
parent={t:list(range(len(groups))) for t in thresholds}; cross_edges={t:0 for t in thresholds}; pairs=[]
def find(p,x):
 while p[x]!=x:
  p[x]=p[p[x]];x=p[x]
 return x
def union(p,a,b):
 a,b=find(p,a),find(p,b)
 if a!=b:p[b]=a
for start in range(0,len(rows),128):
 scores=features[start:start+128] @ features.T
 for local in range(len(scores)):
  i=start+local
  for j in np.flatnonzero(scores[local,i+1:]>=.85)+i+1:
   a,b=rows[i],rows[int(j)];s=float(scores[local,j])
   if a['group_id']==b['group_id']:continue
   for threshold in thresholds:
    if s>=threshold:
     union(parent[threshold],index[a['group_id']],index[b['group_id']])
     if a['split']!=b['split']:cross_edges[threshold]+=1
     if candidate is not None and candidate[(a['task'],a['image_id'])]!=candidate[(b['task'],b['image_id'])]:candidate_cross[threshold]+=1
   if s>=.9 and a['split']!=b['split']:
    pairs.append(dict(task_a=a['task'],id_a=a['image_id'],split_a=a['split'],group_a=a['group_id'],
      task_b=b['task'],id_b=b['image_id'],split_b=b['split'],group_b=b['group_id'],similarity=s))
with (OUT/'similarity_cross_split_pairs_090.csv').open('w',newline='') as f:
 if pairs:
  w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
# Persist old-group -> tentative component mapping for a separate proposed split.
component_roots={g:find(parent[.90], index[g]) for g in groups}
canonical={root:min(g for g in groups if component_roots[g]==root) for root in set(component_roots.values())}
with (OUT/'similarity_components_090.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['group_id','component_id']);w.writeheader()
 for g in groups:w.writerow({'group_id':g,'component_id':canonical[component_roots[g]]})
graph={}
for threshold in thresholds:
 counts={}
 for r in rows:
  root=find(parent[threshold],index[r['group_id']]);counts[root]=counts.get(root,0)+1
 graph[str(threshold)]={'components':len(counts),'largest_component_images':max(counts.values()),
                        'components_over_100_images':sum(v>100 for v in counts.values()),'cross_split_image_pairs':cross_edges[threshold],
                        'candidate_cross_split_image_pairs':candidate_cross[threshold] if candidate is not None else None}

for task in ('apo','fasc'):
 tr=np.array([i for i,r in enumerate(rows) if r['task']==task and r['split']=='train']); va=np.array([i for i,r in enumerate(rows) if r['task']==task and r['split']=='validation'])
 scores=features[va] @ features[tr].T
 for n,i in enumerate(va):
  j=int(np.argmax(scores[n]));other=rows[tr[j]];r=rows[i]; distance=(int(r['dhash'],16)^int(other['dhash'],16)).bit_count()
  records.append(dict(task=task,image_id=r['image_id'],group_id=r['group_id'],nearest_train_id=other['image_id'],nearest_train_group=other['group_id'],
   thumbnail_correlation=float(scores[n,j]),dhash_distance=distance,validation_image=r['image_path'],train_image=other['image_path']))
with (OUT/'cross_split_nearest.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
summary={}
for task in ('apo','fasc'):
 a=[r for r in records if r['task']==task];v=np.array([r['thumbnail_correlation'] for r in a])
 summary[task]={'validation_images':len(a),'median':float(np.median(v)),'p90':float(np.quantile(v,.9)),'p99':float(np.quantile(v,.99)),
  'at_least_0_9':int((v>=.9).sum()),'at_least_0_95':int((v>=.95).sum()),'at_least_0_98':int((v>=.98).sum()),
  'dhash_distance_le4':sum(r['dhash_distance']<=4 for r in a)}
summary['exploratory_similarity_graph']=graph
summary.update(seconds=time.monotonic()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
(OUT/'cross_split_similarity_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
# Show top 12 pairs per task; independent of filenames, not only large-group examples.
for task in ('apo','fasc'):
 a=sorted((r for r in records if r['task']==task),key=lambda r:-r['thumbnail_correlation'])[:12]
 canvas=Image.new('RGB',(768,12*228),'white');d=ImageDraw.Draw(canvas)
 for n,r in enumerate(a):
  d.text((3,n*228+3),f"{r['image_id']} (val) vs {r['nearest_train_id']} (train)   corr={r['thumbnail_correlation']:.3f}  dHash={r['dhash_distance']}",fill='black')
  for j,key in enumerate(('validation_image','train_image')):
   with Image.open(ROOT/r[key]) as im:
    im=im.convert('RGB');im.thumbnail((380,202));canvas.paste(im,(j*384,n*228+22))
 canvas.save(OUT/f'cross_split_{task}_top.jpg',quality=90)
