"""A simple brightness baseline calibrated on training groups only, no learning."""
import csv,hashlib,json,resource,sys,time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'experiments/preprocessing'))
from run import image_array,mask_array,SPLIT_HASHES,sha256
MANIFEST=ROOT/'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
assert sha256(MANIFEST)==SPLIT_HASHES['similarity090']
rows=list(csv.DictReader(MANIFEST.open()));assert len(rows)==3139
SIGMAS=(1.5,3.,6.); THRESHOLDS=np.arange(1,81,2,dtype=np.int16); OPTIONS=[(s,int(t)) for s in SIGMAS for t in THRESHOLDS]

def predictions(a,sigma):
 # Quantization establishes exact, reproducible integer threshold semantics.
 x=np.asarray(np.clip(np.floor((a-cv2.GaussianBlur(a,(0,0),sigma))*255),0,255),dtype=np.uint8)
 return x

def count_bins(score,truth):
 pos=np.bincount(score[truth],minlength=256);neg=np.bincount(score[~truth],minlength=256)
 tp=np.cumsum(pos[::-1])[::-1][THRESHOLDS];fp=np.cumsum(neg[::-1])[::-1][THRESHOLDS]
 return tp,fp

def score_batch(a,y):
 values=[]
 for sigma in SIGMAS:
  tp,fp=count_bins(predictions(a,sigma),y);ys=int(y.sum());p=tp+fp
  dice=(2*tp+1)/(p+ys+1);precision=tp/np.maximum(p,1);recall=tp/max(ys,1)
  values.extend(np.stack((dice,precision,recall,tp,fp),axis=1))
 return np.asarray(values,dtype=np.float64)

t0=time.monotonic(); scores=[]
for n,r in enumerate(rows):
 a=image_array(ROOT/r['image_path'],(512,512)); y=mask_array(ROOT/r['mask_path'],(512,512))>0
 scores.append(score_batch(a,y))
 if (n+1)%500==0:print('processed',n+1,'/',len(rows),flush=True)
scores=np.stack(scores)
selected={};search=[]
for task in ('apo','fasc'):
 indices=[i for i,r in enumerate(rows) if r['task']==task and r['split']=='train'];groups=defaultdict(list)
 for i in indices:groups[rows[i]['component_id']].append(i)
 # Equal component weight; validation data does not participate in selection.
 means=np.stack([scores[indices, :, 0].mean(axis=0),np.stack([scores[ix,:,0].mean(axis=0) for ix in groups.values()]).mean(axis=0)])
 best=int(np.argmax(means[1]));selected[task]=best
 for k,(sigma,threshold) in enumerate(OPTIONS):search.append(dict(task=task,sigma=sigma,threshold=threshold,training_image_dice=float(means[0,k]),training_group_dice=float(means[1,k]),selected=k==best))
with (OUT/'training_search.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=search[0]);w.writeheader();w.writerows(search)
results=[]
for i,r in enumerate(rows):
 if r['split']!='validation':continue
 k=selected[r['task']];dice,precision,recall,tp,fp=scores[i,k];s,threshold=OPTIONS[k]
 results.append(dict(task=r['task'],image_id=r['image_id'],group_id=r['component_id'],sigma=s,threshold=threshold,
                     dice=float(dice),precision=float(precision),recall=float(recall),tp=int(tp),fp=int(fp)))
with (OUT/'validation_per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
summary={}
lookup={(r['task'],r['image_id']):r for r in rows}
for task in ('apo','fasc'):
 q=[r for r in results if r['task']==task];g=defaultdict(list)
 for r in q:g[r['group_id']].append(r)
 summary[task]=dict(n_images=len(q),n_groups=len(g),sigma=OPTIONS[selected[task]][0],threshold=OPTIONS[selected[task]][1],
   image_mean={m:float(np.mean([r[m] for r in q])) for m in ('dice','precision','recall')},
   group_mean={m:float(np.mean([np.mean([r[m] for r in group]) for group in g.values()])) for m in ('dice','precision','recall')})
 # Representative samples are selected deterministically by validation Dice; panels are diagnostic only.
 ordered=sorted(q,key=lambda x:x['dice']); chosen=ordered[:3]+ordered[len(ordered)//2-1:len(ordered)//2+2]+ordered[-3:]
 canvas=Image.new('RGB',(1024,9*280),'white');draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(chosen):
  rec=lookup[(task,r['image_id'])];a=image_array(ROOT/rec['image_path'],(512,512));gt=mask_array(ROOT/rec['mask_path'],(512,512))>0
  pred=predictions(a,r['sigma'])>=r['threshold'];gray=np.uint8(a*255);rgb=np.repeat(gray[...,None],3,axis=-1)
  # Red = prediction only, green = truth only, yellow = intersection.
  overlay=rgb.copy();overlay[pred & ~gt]=[255,30,30];overlay[gt & ~pred]=[30,255,30];overlay[pred & gt]=[255,255,0]
  canvas.paste(Image.fromarray(rgb).resize((256,256)),(0,i*280+20));canvas.paste(Image.fromarray(overlay).resize((256,256)),(264,i*280+20))
  draw.text((0,i*280+3),f"{r['image_id']} Dice={r['dice']:.3f} precision={r['precision']:.3f} recall={r['recall']:.3f}",fill='black')
 canvas.crop((0,0,520,9*280)).save(OUT/f'{task}_validation_panels.jpg',quality=90)
summary['metadata']=dict(manifest_sha256=sha256(MANIFEST),grid='512x512',training_selection='maximum mean component-level Dice',
 threshold_semantics='floor(max(gray - GaussianBlur(gray), 0) * 255) >= integer threshold',
 seconds=time.monotonic()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
 versions=dict(numpy=np.__version__,opencv=cv2.__version__,pillow=Image.__version__))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
