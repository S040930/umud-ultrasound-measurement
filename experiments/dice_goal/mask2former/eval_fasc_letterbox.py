#!/usr/bin/env python3
"""Compare existing Fasc checkpoint on square and aspect-preserved input."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from train import audit, canonical_target, dice, normalized, read_image, semantic_scores, sha256, WEIGHT_SHA256


def letterbox(image):
    h, w = image.shape
    scale = min(512 / h, 768 / w)
    nh, nw = min(512, max(1, round(h * scale))), min(768, max(1, round(w * scale)))
    y, x = (512-nh)//2, (768-nw)//2
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((512,768), np.uint8)
    canvas[y:y+nh,x:x+nw] = resized
    return canvas, (y,x,nh,nw)


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','model-dir','checkpoint','baseline','out'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    rows=list(csv.DictReader(a.manifest.open()));audit(rows,a.root,a.manifest)
    rows=[r for r in rows if r['task']=='fasc' and r['kept']=='1' and r['split']=='validation']
    reference={r['image_id']:float(r['dice512box']) for r in csv.DictReader(a.baseline.open())}
    if set(reference)!={r['image_id'] for r in rows}: raise ValueError('validation ids differ')
    if sha256(a.model_dir/'pytorch_model.bin')!=WEIGHT_SHA256: raise ValueError('pretrained hash mismatch')
    torch.backends.cudnn.benchmark=True
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=Mask2FormerForUniversalSegmentation.from_pretrained(a.model_dir,local_files_only=True,num_labels=2,ignore_mismatched_sizes=True,use_safetensors=False).cuda()
    model.load_state_dict(ck['state']);model.eval()
    proc=Mask2FormerImageProcessor.from_pretrained(a.model_dir,local_files_only=True)
    mean=torch.tensor(proc.image_mean,device='cuda').view(1,3,1,1);std=torch.tensor(proc.image_std,device='cuda').view(1,3,1,1)
    result=[]
    with torch.inference_mode():
        for row in rows:
            im=read_image(a.root/row['image_path']); mask=read_image(a.root/row['mask_path'])
            canvas,(y,x,h,w)=letterbox(im)
            t=torch.from_numpy(canvas.astype(np.float32)/255)[None].cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16): out=model(pixel_values=normalized(t,mean,std))
            scores=semantic_scores(out,t.shape[-2:])[:,:,y:y+h,x:x+w]
            scores=F.interpolate(scores,size=(512,512),mode='bilinear',align_corners=False)
            pred=scores.argmax(1)[0].bool(); truth=torch.from_numpy(canonical_target(mask)).cuda()
            score=dice(pred,truth); old=reference[row['image_id']]
            result.append(dict(image_id=row['image_id'],group_id=row['group_id'],component_id=row['component_id'],image_w=im.shape[1],image_h=im.shape[0],content_w=w,content_h=h,dice512box=score,square_dice=old,delta=score-old))
            if len(result)%100==0:print(len(result),flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'per_image.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=result[0]);wr.writeheader();wr.writerows(result)
    summary={'n':len(result),'square_mean':float(np.mean([r['square_dice'] for r in result])),'letterbox_mean':float(np.mean([r['dice512box'] for r in result])),'delta':float(np.mean([r['delta'] for r in result])),'note':'zero padding visible to model; no pixel_mask; normalized coordinates assume original image/label alignment'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__': main()
