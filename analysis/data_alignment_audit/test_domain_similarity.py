"""Exploratory test/labelled-image similarity; never trains on test data."""
import csv,hashlib,json,resource,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
old=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'; new=OUT/'proposed_similarity_split_090_v2.csv'
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
assert sha256(old)=='f377a371701cc0af546e59eebfdc1317af031f4080efbe2425a21523a26efc08'
assert sha256(new)=='4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4'
rows=[r for r in csv.DictReader(old.open()) if r['kept']=='1']; assert len(rows)==3139
candidate_rows={(r['task'],r['image_id']):r for r in csv.DictReader(new.open())}; assert len(candidate_rows)==len(rows)
candidate={k:r['split'] for k,r in candidate_rows.items()}
tests=sorted((ROOT/'umud-dataset/test_images_v2/test_set_v2').glob('*'));tests=[p for p in tests if p.suffix.lower() in ('.tif','.tiff','.png')];assert len(tests)==309 and len({p.name for p in tests})==309
start=time.monotonic()
def feature(path):
 with Image.open(path) as im:
  a=np.asarray(im.convert('L').resize((160,160),Image.Resampling.BILINEAR),dtype=np.float32)[16:144,16:144]
  a-=cv2.GaussianBlur(a,(0,0),2.0);a=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA);a-=a.mean();v=a.flatten();return v/max(np.linalg.norm(v),1e-8)
feat=np.stack([feature(ROOT/r['image_path']) for r in rows]);test_feat=np.stack([feature(p) for p in tests]);scores=test_feat @ feat.T
validation_nearest=[]
for task in ('apo','fasc'):
 for split in ('historical','similarity090'):
  def split_of(r):return r['split'] if split=='historical' else candidate[(r['task'],r['image_id'])]
  tr=np.array([j for j,r in enumerate(rows) if r['task']==task and split_of(r)=='train'])
  val=np.array([j for j,r in enumerate(rows) if r['task']==task and split_of(r)=='validation'])
  vs=feat[val] @ feat[tr].T
  for i,ind in enumerate(val):
   r=rows[int(ind)];j=int(tr[np.argmax(vs[i])]);match=rows[j]
   group=r['group_id'] if split=='historical' else candidate_rows[(task,r['image_id'])]['component_id']
   validation_nearest.append(dict(task=task,split=split,image_id=r['image_id'],group_id=group,nearest_train_id=match['image_id'],similarity=float(vs[i].max())))
with (OUT/'validation_nearest_by_split.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=validation_nearest[0]);w.writeheader();w.writerows(validation_nearest)
out=[]
for i,p in enumerate(tests):
 digest=sha256(p)
 with Image.open(p) as im:
  width,height=im.size
  decoded=np.asarray(im.convert('L'))
  gray_digest=hashlib.sha256(str(decoded.shape).encode()+decoded.tobytes()).hexdigest()
 for task in ('apo','fasc'):
  for split in ('historical','similarity090'):
   idx=np.array([j for j,r in enumerate(rows) if r['task']==task and (r['split'] if split=='historical' else candidate[(r['task'],r['image_id'])])=='train'])
   j=int(idx[np.argmax(scores[i,idx])]);match=rows[j]
   out.append(dict(test_id=p.name,test_width=width,test_height=height,test_sha256=digest,task=task,split=split,nearest_train_id=match['image_id'],
                   nearest_train_image=match['image_path'],nearest_train_group=match['group_id'],similarity=float(scores[i,j]),
                   any_labelled_file_hash_match=any(r['image_sha256']==digest for r in rows if r['task']==task),
                   any_labelled_gray_hash_match=any(r['decoded_gray_sha256']==gray_digest for r in rows if r['task']==task)))
with (OUT/'test_nearest_train.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
summary={}
for task in ('apo','fasc'):
 summary[task]={}
 for split in ('historical','similarity090'):
  vals=[r for r in out if r['task']==task and r['split']==split];v=np.array([r['similarity'] for r in vals]);
  q=[r for r in validation_nearest if r['task']==task and r['split']==split];z=np.array([r['similarity'] for r in q]);groups={}
  for r in q:groups.setdefault(r['group_id'],[]).append(r['similarity'])
  summary[task][split]=dict(n=len(vals),median=float(np.median(v)),p90=float(np.quantile(v,.9)),at_least_085=int((v>=.85).sum()),at_least_090=int((v>=.9).sum()),file_sha256_matches=sum(r['any_labelled_file_hash_match'] for r in vals),gray_sha256_matches=sum(r['any_labelled_gray_hash_match'] for r in vals),
    validation_n=len(q),validation_median=float(np.median(z)),validation_p90=float(np.quantile(z,.9)),validation_at_least_090=int((z>=.9).sum()),validation_group_mean=float(np.mean([np.mean(g) for g in groups.values()])))
  chosen=sorted(vals,key=lambda r:-r['similarity'])[:12]
  canvas=Image.new('RGB',(768,12*228),'white');d=ImageDraw.Draw(canvas)
  for k,r in enumerate(chosen):
   d.text((3,k*228+3),f"{r['test_id']} (test) vs {r['nearest_train_id']} (train) score={r['similarity']:.3f}",fill='black')
   for j,path in enumerate((ROOT/'umud-dataset/test_images_v2/test_set_v2'/r['test_id'],ROOT/r['nearest_train_image'])):
    with Image.open(path) as im:
     im=im.convert('RGB');im.thumbnail((380,202));canvas.paste(im,(j*384,k*228+22))
  canvas.save(OUT/f'test_nearest_{task}_{split}.jpg',quality=90)
summary['seconds']=time.monotonic()-start;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
(OUT/'test_domain_similarity_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
