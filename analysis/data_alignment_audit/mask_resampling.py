"""Audit validation masks one at a time; ~2 min, 1 CPU, <1 GiB RAM, <2 MiB output."""
import collections, csv, json, time, resource
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
rows=list(csv.DictReader((ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv').open()))
rows=[r for r in rows if r['kept']=='1' and r['split']=='validation']
results=[]; t0=time.monotonic(); hist=collections.Counter()
for r in rows:
 with Image.open(ROOT/r['mask_path']) as im:
  im=im.convert('L'); vals,n=np.unique(np.asarray(im),return_counts=True)
  hist.update({f"{r['task']}:{int(x)}":int(v) for x,v in zip(vals,n)})
  small=im.width<=512 and im.height<=512
  box=np.asarray(im.resize((512,512),Image.Resampling.BOX)); near=np.asarray(im.resize((512,512),Image.Resampling.NEAREST))
  current=(near>127) if small else (box>0)
  quarter=box>63
  nearest=near>127
  row={'task':r['task'],'image_id':r['image_id'],'mask_width':im.width,'mask_height':im.height,'source_nonbinary_pixels':int(n[(vals!=0)&(vals!=255)].sum()),'source_pixels':im.width*im.height,'current_pixels':int(current.sum())}
  for name,alt in [('box25',quarter),('nearest',nearest)]:
   a=int(current.sum()); b=int(alt.sum()); intersection=int(np.count_nonzero(current & alt))
   row[name+'_pixels']=b; row[name+'_dice']=2*intersection/(a+b) if a+b else 1.0
   row[name+'_lost_fraction']=(a-intersection)/a if a else 0.0
   row[name+'_added_fraction']=(b-intersection)/b if b else 0.0
   row[name+'_empty']=int(not b)
  results.append(row)
with (OUT/'resampling_per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
summary={}
for task in ('apo','fasc'):
 q=[r for r in results if r['task']==task]; stats={'n':len(q),'current_empty':sum(r['current_pixels']==0 for r in q),'nonbinary_source_images':sum(r['source_nonbinary_pixels']>0 for r in q),'source_nonbinary_fraction':sum(r['source_nonbinary_pixels'] for r in q)/sum(r['source_pixels'] for r in q)}
 for key in ('current_pixels','box25_pixels','nearest_pixels','box25_dice','nearest_dice','box25_lost_fraction','nearest_lost_fraction'):
  arr=np.array([r[key] for r in q]);stats[key]={'mean':float(arr.mean()),'median':float(np.median(arr)),'p10':float(np.quantile(arr,.1)),'p90':float(np.quantile(arr,.9))}
 stats['box25_empty']=sum(r['box25_empty'] for r in q); stats['nearest_empty']=sum(r['nearest_empty'] for r in q)
 summary[task]=stats
summary['elapsed_seconds']=time.monotonic()-t0;summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
summary['versions']={'numpy':np.__version__,'pillow':Image.__version__}
(OUT/'resampling_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));(OUT/'source_value_histogram.json').write_text(json.dumps(dict(hist),indent=2))
print(json.dumps(summary,indent=2))
