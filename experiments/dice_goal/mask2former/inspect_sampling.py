#!/usr/bin/env python3
"""Measure actual loss-point coverage for matched Fasc foreground masks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from transformers.models.mask2former.modeling_mask2former import sample_point
from train import Images, audit, collate_train, normalized, sha256, WEIGHT_SHA256


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','model-dir','checkpoint','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--samples',type=int,default=64)
    args=p.parse_args()
    rows=list(csv.DictReader(args.manifest.open()));audit(rows,args.root,args.manifest)
    rows=[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']=='train']
    if sha256(args.model_dir/'pytorch_model.bin')!=WEIGHT_SHA256:raise ValueError('weight hash mismatch')
    torch.manual_seed(0);np.random.seed(0);torch.cuda.manual_seed_all(0)
    rng=np.random.default_rng(0); rows=[rows[i] for i in rng.choice(len(rows),min(args.samples,len(rows)),replace=False)]
    model=Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir,local_files_only=True,num_labels=2,ignore_mismatched_sizes=True,use_safetensors=False).cuda()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True); model.load_state_dict(ck['state']); model.eval()
    proc=Mask2FormerImageProcessor.from_pretrained(args.model_dir,local_files_only=True)
    mean=torch.tensor(proc.image_mean,device='cuda').view(1,3,1,1);std=torch.tensor(proc.image_std,device='cuda').view(1,3,1,1)
    criterion=model.criterion; original_loss=criterion.loss_masks; original_sample=criterion.sample_points_using_uncertainty
    captured=[]; current={}; counter={'batch':0,'layer':0}
    uniform_rng=torch.Generator(device='cuda').manual_seed(12345)
    def sample_wrapper(*a,**kw):
        coords=original_sample(*a,**kw)
        target=current.get('target')
        if target is not None:
            nonempty=(target.flatten(1).sum(1)>0)&(target.flatten(1).mean(1)<0.5)
            if nonempty.any():
                t=target[nonempty,None]; c=coords[nonempty]
                label=sample_point(t,c,align_corners=False).squeeze(1)
                near=sample_point(F.max_pool2d(t,5,stride=1,padding=2),c,align_corners=False).squeeze(1)
                u=torch.rand(c.shape,device='cuda',generator=uniform_rng)
                ul=sample_point(t,u,align_corners=False).squeeze(1)
                un=sample_point(F.max_pool2d(t,5,stride=1,padding=2),u,align_corners=False).squeeze(1)
                for fg,adj,uf,ua in zip(label,near,ul,un):
                    captured.append({'batch':counter['batch'],'loss_call':counter['layer'],'points':int(fg.numel()),'foreground_points':int((fg>=.5).sum()),'near_2px_points':int((adj>=.5).sum()),'uniform_foreground_points':int((uf>=.5).sum()),'uniform_near_2px_points':int((ua>=.5).sum()),'foreground_soft_sum':float(fg.sum())})
        return coords
    def loss_wrapper(masks_queries_logits,mask_labels,indices,num_masks):
        target,_=criterion._pad_images_to_max_in_batch(mask_labels)
        current['target']=target[criterion._get_targets_permutation_indices(indices)]
        try:return original_loss(masks_queries_logits,mask_labels,indices,num_masks)
        finally:current.clear();counter['layer']+=1
    criterion.sample_points_using_uncertainty=sample_wrapper;criterion.loss_masks=loss_wrapper
    loader=DataLoader(Images(args.root,rows,'fasc',True),batch_size=4,num_workers=0,shuffle=False,collate_fn=collate_train)
    with torch.no_grad():
        for i,(x,m,c) in enumerate(loader):
            counter.update(batch=i,layer=0)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                model(pixel_values=normalized(x.cuda(),mean,std),mask_labels=[v.cuda() for v in m],class_labels=[v.cuda() for v in c])
            print(i+1,flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'per_mask_call.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['batch','loss_call','points','foreground_points','near_2px_points','uniform_foreground_points','uniform_near_2px_points','foreground_soft_sum']);w.writeheader();w.writerows(captured)
    if not captured:raise RuntimeError('no matched foreground samples')
    points=sum(r['points'] for r in captured)
    s={'sampled_train_images':len(rows),'matched_foreground_mask_calls':len(captured),'checkpoint_epoch':ck['epoch'],'seed':0,'points':points,'foreground_fraction':sum(r['foreground_points'] for r in captured)/points,'near_2px_fraction':sum(r['near_2px_points'] for r in captured)/points,'uniform_foreground_fraction':sum(r['uniform_foreground_points'] for r in captured)/points,'uniform_near_2px_fraction':sum(r['uniform_near_2px_points'] for r in captured)/points,'note':'training images and augmentation, checkpoint evaluation mode; auxiliary decoder loss calls repeated, not independent samples; foreground inferred as nonempty mask under half image'}
    (args.out/'summary.json').write_text(json.dumps(s,indent=2)); print(json.dumps(s),flush=True)

if __name__=='__main__':main()
