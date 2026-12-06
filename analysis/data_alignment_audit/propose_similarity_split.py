"""Build an explicitly experimental group split; never modify the historical split."""
import csv,hashlib,json,random,time,resource
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
MANIFEST=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
COMPONENTS=OUT/'similarity_components_090.csv'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(MANIFEST)=='f377a371701cc0af546e59eebfdc1317af031f4080efbe2425a21523a26efc08'
t=time.monotonic(); original=list(csv.DictReader(MANIFEST.open())); kept=[r for r in original if r['kept']=='1']
component={r['group_id']:r['component_id'] for r in csv.DictReader(COMPONENTS.open())}
assert set(component)=={r['group_id'] for r in kept}
units=defaultdict(lambda:np.zeros(2,dtype=np.int64));ids={'apo':0,'fasc':1}
for r in kept:units[component[r['group_id']]][ids[r['task']]]+=1
assert sum(int(v[0]) for v in units.values())==1048 and sum(int(v[1]) for v in units.values())==2091
# Deterministic large-group-first allocation, minimizing squared task-count deviations.
target=np.array([1048,2091],dtype=float)/5
rng=random.Random(42); order=list(units);rng.shuffle(order);order.sort(key=lambda x:-float(np.linalg.norm(units[x]/target)))
folds=np.zeros((5,2),dtype=np.int64);assign={}
for key in order:
 scores=[]
 for fold in range(5):
  trial=folds.copy();trial[fold]+=units[key];scores.append(float(np.square((trial-target)/target).sum()))
 best=min(scores);candidates=[i for i,s in enumerate(scores) if abs(s-best)<1e-12];choice=rng.choice(candidates)
 folds[choice]+=units[key];assign[key]=choice
# Select the validation fold only by group concentration, not model metrics.
concentration=[]
for fold in range(5):
 worst=max(max([int(units[k][j]) for k in order if assign[k]==fold],default=0)/max(int(folds[fold,j]),1) for j in range(2))
 concentration.append(worst)
validation_fold=min(range(5),key=lambda f:(concentration[f],f))
for r in kept:
 r['historical_fold']=r['fold'];r['historical_split']=r['split'];r['component_id']=component[r['group_id']];r['fold']=str(assign[r['component_id']]);r['split']='validation' if int(r['fold'])==validation_fold else 'train'
assert all(len({r['fold'] for r in kept if r['component_id']==c})==1 for c in units)
assert len({(r['task'],r['image_id']) for r in kept})==len(kept)
for h in ('image_sha256','decoded_gray_sha256'):
 fold_by_hash=defaultdict(set)
 for r in kept:fold_by_hash[r[h]].add(r['fold'])
 assert all(len(v)==1 for v in fold_by_hash.values()),h
path=OUT/'proposed_similarity_split_090_v2.csv'
with path.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(kept[0]));w.writeheader();w.writerows(kept)
oldval={(r['task'],r['image_id']) for r in kept if r['historical_split']=='validation'}
newval={(r['task'],r['image_id']) for r in kept if r['split']=='validation'}
summary={'status':'exploratory proposed split, NOT independent patient/video split; requires retraining',
 'source_manifest_sha256':digest(MANIFEST),'component_mapping_sha256':digest(COMPONENTS),'candidate_manifest_sha256':digest(path),
 'threshold':.90,'seed':42,'validation_fold':validation_fold,'validation_fold_rule':'minimize maximum per-task component proportion','fold_max_component_proportions':concentration,'fold_counts':[{'apo':int(v[0]),'fasc':int(v[1])} for v in folds],
 'components':len(units),'largest_component_images':int(max(map(sum,units.values()))),'historical_validation_images':len(oldval),
 'candidate_validation_images':len(newval),'validation_intersection':len(oldval & newval),
 'seconds':time.monotonic()-t,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
(OUT/'proposed_similarity_split_090_v2_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
