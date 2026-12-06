#!/usr/bin/env python3
"""Recompute canonical Fasc geometry from HRNet's selected checkpoint."""
import argparse,csv,importlib.util,sys
from pathlib import Path
import numpy as np,torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader
from run import Images,Net,audit,sha256,WEIGHT

def main():
 p=argparse.ArgumentParser()
 for n in ('root','manifest','weights','checkpoint','thin-script','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();assert sha256(a.weights)==WEIGHT
 rows=list(csv.DictReader(a.manifest.open()));audit(rows,a.root,a.manifest);rows=[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']=='validation']
 sp=importlib.util.spec_from_file_location('geometry',a.thin_script);geometry=importlib.util.module_from_spec(sp);sp.loader.exec_module(geometry)
 net=Net().cuda().eval();net.load_state_dict(torch.load(a.checkpoint,map_location='cuda',weights_only=True)['state']);torch.backends.cudnn.benchmark=True
 loader=DataLoader(Images(a.root,rows,'canonical'),batch_size=1,num_workers=2);out=[]
 with torch.inference_mode():
  for x,y,idx in loader:
   with torch.autocast('cuda',dtype=torch.bfloat16):p=(net(x.cuda()).float().sigmoid()>.5)[0,0].cpu().numpy()
   g=y[0,0].bool().numpy();n=int(g.sum());m=int(p.sum());tp=int((g&p).sum());dp=ndi.distance_transform_edt(~p) if m else np.full(g.shape,np.inf);dg=ndi.distance_transform_edt(~g) if n else np.full(g.shape,np.inf);gs=geometry.thin(g);ps=geometry.thin(p)
   out.append({'image_id':rows[int(idx[0])]['image_id'],'dice':(2*tp+1)/(m+n+1),'recall':tp/n if n else None,'precision':tp/m if m else None,'truth_within_2px':float((dp[g]<=2).mean()) if n else None,'pred_within_2px':float((dg[p]<=2).mean()) if m else None,'truth_width_proxy':n/int(gs.sum()) if gs.any() else None,'pred_width_proxy':m/int(ps.sum()) if ps.any() else None})
   if len(out)%50==0:print(len(out),flush=True)
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':main()
