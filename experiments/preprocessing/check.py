"""CPU preflight using real retained samples and a tiny test model; no training claims."""
import csv, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import run
ROOT=Path(__file__).resolve().parents[2]
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
assert run.sha256(manifest)==run.MANIFEST_HASH
rows=list(csv.DictReader(manifest.open()))
for task in ('apo','fasc'):
 samples=[r for r in rows if r['task']==task and r['kept']=='1' and r['split']=='validation'][:2]
 for r in samples:
  assert run.sha256(ROOT/r['image_path'])==r['image_sha256']
  assert run.sha256(ROOT/r['mask_path'])==r['mask_sha256']
 for label,size in run.SIZES.items():
  dataset=run.Masks(samples,ROOT,size,False)
  x,y=next(iter(DataLoader(dataset,batch_size=2)))
  assert x.shape==(2,1,size[1],size[0]) and y.shape==(2,1,512,512)
  assert np.array_equal(y[0,0].numpy(),run.mask_array(ROOT/samples[0]['mask_path'],(512,512)))
  model=nn.Conv2d(1,1,3,padding=1); probability=run.evaluation_probabilities(model(x))
  assert probability.shape==(2,1,512,512)
  records=run.validate(model,DataLoader(dataset,batch_size=2),samples,torch.device('cpu'))
  pred=probability.detach().numpy()[0,0]>.5; target=y.numpy()[0,0]>0
  expected=(2*int((pred&target).sum())+1)/(int(pred.sum())+int(target.sum())+1)
  assert abs(expected-records[0]['dice'])<1e-12
  random.seed(42);train=run.Masks(samples,ROOT,size,True);a,b=train[0]
  assert a.shape==b.shape==(1,size[1],size[0]) and 0<=float(a.min())<=float(a.max())<=1
  loss=run.loss_fn(model(a[None]),b[None]);loss.backward(); assert torch.isfinite(loss)
  print(task,label,'verified',flush=True)
print('CPU preflight passed; tiny test model only')
# Candidate split uses merged components, not the historical dHash group, for reporting.
candidate=ROOT/'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
assert run.sha256(candidate)==run.SPLIT_HASHES['similarity090']
candidates=[r for r in csv.DictReader(candidate.open()) if r['task']=='fasc' and r['split']=='validation'][:2]
data=run.Masks(candidates,ROOT,run.SIZES['wide384x576'],False)
results=run.validate(nn.Conv2d(1,1,1),DataLoader(data,batch_size=2),candidates,torch.device('cpu'))
assert [r['group_id'] for r in results]==[r['component_id'] for r in candidates]
print('Candidate split uses similarity components for reporting')

# Ensure contrast changes pixels only, with unchanged labels and grid.
raw=run.Masks(candidates,ROOT,run.SIZES['square512'],False,'raw'); contrast=run.Masks(candidates,ROOT,run.SIZES['square512'],False,'autocontrast')
x0,y0=raw[0];x1,y1=contrast[0];assert torch.equal(y0,y1) and x0.shape==x1.shape and not torch.equal(x0,x1) and 0<=float(x1.min())<=float(x1.max())<=1
print('Autocontrast input verified; labels unchanged')
