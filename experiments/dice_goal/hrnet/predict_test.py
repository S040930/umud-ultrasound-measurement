#!/usr/bin/env python3
"""Predict unlabeled test masks, streaming images; no test labels used."""
import argparse,csv,json,time,resource
from pathlib import Path
import cv2,numpy as np,torch
from run import Net,sha256,WEIGHT
p=argparse.ArgumentParser()
for x in ('images','checkpoint','weights','out'):p.add_argument('--'+x,type=Path,required=True)
a=p.parse_args();assert sha256(a.weights)==WEIGHT;a.out.mkdir(parents=True,exist_ok=False);(a.out/'masks512').mkdir();(a.out/'masks_native').mkdir()
ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=Net().cuda().eval();m.load_state_dict(ck['state']);torch.backends.cudnn.benchmark=True;torch.cuda.reset_peak_memory_stats();t=time.monotonic();records=[]
files=sorted(x for x in a.images.iterdir() if x.suffix.lower() in ('.tif','.tiff','.png','.jpg','.jpeg'));assert files
with torch.inference_mode():
 for path in files:
  im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
  if im is None:raise ValueError(path)
  x=cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA).astype(np.float32)/255
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=(m(torch.from_numpy(x)[None,None].cuda()).float().sigmoid()[0,0]>.5).cpu().numpy().astype(np.uint8)*255
  native=cv2.resize(pred,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)
  assert cv2.imwrite(str(a.out/'masks512'/(path.name+'.png')),pred) and cv2.imwrite(str(a.out/'masks_native'/(path.name+'.png')),native)
  records.append({'image_id':path.name,'width':im.shape[1],'height':im.shape[0],'pred_pixels_512':int((pred>0).sum()),'pred_fraction_512':float((pred>0).mean())})
with (a.out/'per_image.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
(a.out/'summary.json').write_text(json.dumps({'n':len(files),'checkpoint_epoch':ck['epoch'],'elapsed_seconds':time.monotonic()-t,'gpu_peak_gib':torch.cuda.max_memory_allocated()/2**30,'rss_peak_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,'threshold':0.5,'labels_available':False},indent=2))
