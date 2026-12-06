"""Measure label-grid round-trip fidelity; no model or real predictions involved."""
import csv,json,time,resource
from pathlib import Path
import numpy as np
import torch
import run
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'analysis/data_alignment_audit'
manifest=ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv'
assert run.sha256(manifest)==run.MANIFEST_HASH
torch.set_num_threads(2); t=time.monotonic(); results=[]
for r in csv.DictReader(manifest.open()):
 if r['kept']!='1' or r['split']!='validation': continue
 path=ROOT/r['mask_path']; target=run.mask_array(path,run.EVAL_SIZE)>0
 wide=run.mask_array(path,run.SIZES['wide384x576'])
 # Treat the binary wide label as a probability map, then apply the planned evaluation mapping.
 mapped=torch.nn.functional.interpolate(torch.from_numpy(wide)[None,None],size=(512,512),mode='bilinear',align_corners=False)[0,0].numpy()>.5
 tp=int((mapped & target).sum()); a=int(mapped.sum()); b=int(target.sum())
 results.append(dict(task=r['task'],image_id=r['image_id'],group_id=r['group_id'],dice=(2*tp+1)/(a+b+1),reference_pixels=b,mapped_pixels=a,tp=tp))
with (OUT/'grid_roundtrip_per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
summary={}
for task in ('apo','fasc'):
 q=[r for r in results if r['task']==task]; d=np.array([r['dice'] for r in q]);summary[task]=dict(n=len(q),mean=float(d.mean()),median=float(np.median(d)),p10=float(np.quantile(d,.1)),p90=float(np.quantile(d,.9)))
summary['seconds']=time.monotonic()-t;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
(OUT/'grid_roundtrip_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
