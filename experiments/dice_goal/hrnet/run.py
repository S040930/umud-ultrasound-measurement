#!/usr/bin/env python3
"""Fasc HRNet-W18 baseline: train, smoke, evaluate. Streams audited images."""
import argparse,csv,json,os,random,resource,sys,time
from pathlib import Path
import cv2,numpy as np,torch,timm
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'mask2former'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from train import audit,read_image,target,canonical_target,sha256
from train_native import aug,dice_loss,tversky_loss

WEIGHT='357e0f9eeff80b2b4fd85908295a1a28ca9448e590f4e1a3483d4ba4b90c75a7'
class Net(nn.Module):
 def __init__(self,weights=None):
  super().__init__(); self.backbone=timm.create_model('hrnet_w18.ms_in1k',pretrained=False)
  if weights:
   sd=load_file(str(weights)); self.backbone.load_state_dict(sd,strict=True)
  self.head=nn.Conv2d(270,1,1)
 def forward(self,x):
  size=x.shape[-2:];x=x.expand(-1,3,-1,-1);b=self.backbone
  x=b.act1(b.bn1(b.conv1(x)));x=b.act2(b.bn2(b.conv2(x)));v=b.stages(x)
  v=[v[0]]+[F.interpolate(y,size=v[0].shape[-2:],mode='bilinear',align_corners=False) for y in v[1:]]
  return F.interpolate(self.head(torch.cat(v,1)),size=size,mode='bilinear',align_corners=False)
class Images(Dataset):
 def __init__(self,root,rows,mode):self.root,self.rows,self.mode=root,rows,mode
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];im=read_image(self.root/r['image_path']);mask=read_image(self.root/r['mask_path'])
  if self.mode=='train':
   x=cv2.resize(im,(768,512),interpolation=cv2.INTER_AREA);y=target(mask,(512,768));rng=np.random.default_rng((torch.initial_seed()+i*7919)%(2**32));x,y=aug(x,y,rng)
  else:
   wh=(768,512) if self.mode=='grid' else (512,512);x=cv2.resize(im,wh,interpolation=cv2.INTER_AREA).astype(np.float32)/255
   y=target(mask,(512,768)) if self.mode=='grid' else canonical_target(mask).astype(np.uint8)
  return torch.from_numpy(np.ascontiguousarray(x))[None].float(),torch.from_numpy(np.ascontiguousarray(y))[None].float(),i
@torch.no_grad()
def evaluate(model,loader,rows,device):
 model.eval();out=[]
 for x,y,idx in loader:
  with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x.to(device))
  q=(logits.float().sigmoid()>.5).cpu();truth=y.bool();tp=(q&truth).sum((1,2,3));n=q.sum((1,2,3));m=truth.sum((1,2,3));d=(2*tp+1)/(n+m+1)
  for j,k in enumerate(idx.tolist()):out.append((rows[k]['image_id'],float(d[j])))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['smoke','train','eval'],required=True);p.add_argument('--batch',type=int,choices=[4,8],default=8);p.add_argument('--checkpoint',type=Path);p.add_argument('--precision-tversky',action='store_true');a=p.parse_args()
 if sha256(a.weights)!=WEIGHT:raise ValueError('pretrained checksum mismatch')
 rows=list(csv.DictReader(a.manifest.open()));audit(rows,a.root,a.manifest)
 tr=[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']=='train'];va=[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']=='validation']
 assert (len(tr),len(va))==(1673,418)
 torch.manual_seed(0);np.random.seed(0);random.seed(0);torch.backends.cudnn.benchmark=True
 a.out.mkdir(parents=True,exist_ok=False);dev=torch.device('cuda');model=Net(a.weights if a.mode!='eval' else None).to(dev)
 if a.checkpoint:model.load_state_dict(torch.load(a.checkpoint,map_location=dev,weights_only=True)['state'])
 loaders={mode:DataLoader(Images(a.root,va,mode),batch_size=4,num_workers=2,pin_memory=True) for mode in ('grid','canonical')}
 def save_eval():
  vals=evaluate(model,loaders['canonical'],va,dev)
  with (a.out/'per_image.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['image_id','dice512box']);w.writerows(vals)
  mean=float(np.mean([x[1] for x in vals]));(a.out/'evaluation.json').write_text(json.dumps({'dice512box':mean,'n':len(vals)},indent=2));return mean
 if a.mode=='eval':print('canonical',save_eval(),flush=True);return
 loader=DataLoader(Images(a.root,tr,'train'),batch_size=a.batch,shuffle=True,num_workers=4,pin_memory=True,drop_last=False,persistent_workers=True)
 acc=8//a.batch;steps=(len(loader)+acc-1)//acc;opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-4,total_steps=40*steps,pct_start=.1)
 config={'architecture':'hrnet_w18.ms_in1k','weight_sha256':WEIGHT,'seed':0,'epochs':40,'batch':a.batch,'accumulation':acc,'lr':3e-4,'weight_decay':1e-4,'torch':str(torch.__version__),'timm':timm.__version__,'gpu':torch.cuda.get_device_name(0),'loss':'bce+tversky(alpha=0.7,beta=0.3)' if a.precision_tversky else 'bce+dice','selection':'512x768 grid Dice','inference':'512x512 direct'};(a.out/'config.json').write_text(json.dumps(config,indent=2))
 best=-1;begin=time.time();torch.cuda.reset_peak_memory_stats()
 for ep in range(40):
  model.train();opt.zero_grad(set_to_none=True);total=0;t0=time.time()
  for step,(x,y,_) in enumerate(loader):
   x=x.to(dev);y=y.to(dev)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x)
   z=z.float();loss=F.binary_cross_entropy_with_logits(z,y)+(tversky_loss(z,y,alpha=0.7,beta=0.3) if a.precision_tversky else dice_loss(z,y))
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   (loss/acc).backward();total+=loss.item()
   if (step+1)%acc==0 or step+1==len(loader):
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise RuntimeError('nonfinite gradient')
    opt.step();sched.step();opt.zero_grad(set_to_none=True)
   if a.mode=='smoke' and step+1==acc:break
  grid=evaluate(model,loaders['grid'],va,dev);score=float(np.mean([v for _,v in grid]));ck={'state':model.state_dict(),'epoch':ep+1,'grid_dice':score,'config':config}
  torch.save(ck,a.out/'last.pt')
  if score>best:best=score;torch.save(ck,a.out/'best.pt')
  record={'epoch':ep+1,'loss':total/(step+1),'grid_dice':score,'elapsed_epoch':time.time()-t0,'gpu_peak_gib':torch.cuda.max_memory_allocated()/2**30,'rss_peak_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
  with (a.out/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  print(json.dumps(record),flush=True)
  if a.mode=='smoke':break
 model.load_state_dict(torch.load(a.out/'best.pt',map_location=dev,weights_only=True)['state']);score=save_eval()
 (a.out/'result.json').write_text(json.dumps({'best_grid_dice':best,'canonical_dice':score,'elapsed_seconds':time.time()-begin,'smoke':a.mode=='smoke'},indent=2));print('canonical',score,flush=True)
if __name__=='__main__':main()
