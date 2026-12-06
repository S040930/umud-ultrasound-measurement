#!/usr/bin/env python3
"""Compare canonical U-Net geometry with saved Mask2Former diagnostics.

Runs one image at a time. Panels show image, ground truth, U-Net and M2F
prediction overlays; green is agreement, red is missed truth, cyan is FP.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from train import Images, audit, normalized, semantic_scores


def overlay(image, truth, pred):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    out[truth & ~pred] = (0, 0, 255)       # red: FN
    out[~truth & pred] = (255, 255, 0)     # cyan: FP
    out[truth & pred] = (0, 255, 0)        # green: TP
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ('root', 'manifest', 'unet-checkpoint', 'model-dir', 'm2f-checkpoint', 'thin-script', 'reference', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    rows = list(csv.DictReader(args.manifest.open()))
    audit(rows, args.root, args.manifest)
    rows = [r for r in rows if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    reference = {r['image_id']: r for r in csv.DictReader(args.reference.open())}
    assert len(rows) == len(reference) == 418
    spec = importlib.util.spec_from_file_location('geometry', args.thin_script)
    geometry = importlib.util.module_from_spec(spec); spec.loader.exec_module(geometry)
    ck = torch.load(args.unet_checkpoint, map_location='cpu', weights_only=True)
    unet = smp.Unet(ck['encoder'], encoder_weights=None, in_channels=1, classes=1,
                    decoder_attention_type=ck.get('attn')).cuda().eval()
    unet.load_state_dict({k:v.float() for k,v in ck['state'].items()})
    mck = torch.load(args.m2f_checkpoint, map_location='cpu', weights_only=True)
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir, local_files_only=True,
        num_labels=2, ignore_mismatched_sizes=True, use_safetensors=False).cuda().eval()
    m2f.load_state_dict(mck['state'])
    proc = Mask2FormerImageProcessor.from_pretrained(args.model_dir, local_files_only=True)
    mean = torch.tensor(proc.image_mean, device='cuda').view(1,3,1,1)
    std = torch.tensor(proc.image_std, device='cuda').view(1,3,1,1)
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()
    loader = DataLoader(Images(args.root, rows, 'fasc', False), batch_size=1, num_workers=2)
    chosen = {'image_2148.tif','image_2291.tif','image_2179.tif','image_2292.tif',
              'image_2287.tif','image_0724.tif','image_0722.tif','image_0690.tif',
              'image_0684.tif','image_1784.tif','image_2591.tif','image_2403.tif','image_2580.tif'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'panels').mkdir(exist_ok=True)
    recs=[]
    with torch.inference_mode():
        for x, gt, idx in loader:
            row=rows[int(idx[0])]; ref=reference[row['image_id']]; x=x.cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=(torch.sigmoid(unet(x[:,None])).float()[0,0] > .5).cpu().numpy()
                if row['image_id'] in chosen:
                    out=m2f(pixel_values=normalized(x,mean,std))
                    mp=semantic_scores(out,x.shape[-2:]).argmax(1)[0].cpu().numpy().astype(bool)
            truth=gt[0].numpy().astype(bool); n=int(truth.sum()); m=int(pred.sum()); tp=int((truth & pred).sum())
            d=(2*tp+1)/(n+m+1)
            dp=ndi.distance_transform_edt(~pred) if m else np.full(truth.shape,np.inf)
            dg=ndi.distance_transform_edt(~truth) if n else np.full(truth.shape,np.inf)
            gs=geometry.thin(truth); ps=geometry.thin(pred)
            labels,count=ndi.label(truth,structure=np.ones((3,3),dtype=np.uint8))
            sizes=np.bincount(labels.ravel(),minlength=count+1)[1:]
            near=ndi.maximum_filter(pred.astype(np.uint8),size=5).astype(bool)
            hits=np.bincount(labels[near & truth],minlength=count+1)[1:]
            recs.append(dict(image_id=row['image_id'],group_id=row['group_id'],component_id=row['component_id'],
                dice=d,reference_dice=float(ref['baseline_dice']),truth_pixels=n,pred_pixels=m,tp=tp,
                recall=tp/n if n else None,precision=tp/m if m else None,
                truth_within_1px=float((dp[truth]<=1).mean()) if n else None,
                truth_within_2px=float((dp[truth]<=2).mean()) if n else None,
                pred_within_2px=float((dg[pred]<=2).mean()) if m else None,
                truth_width_proxy=n/int(gs.sum()) if gs.any() else None,
                pred_width_proxy=m/int(ps.sum()) if ps.any() else None,
                missed_component_pixel_fraction=float(sizes[hits==0].sum()/n) if n else None))
            if row['image_id'] in chosen:
                md=(2*int((truth&mp).sum())+1)/(int(truth.sum())+int(mp.sum())+1)
                if abs(md-float(ref['dice512box'])) > .003:
                    raise ValueError(f'M2F reconstruction mismatch {row["image_id"]}: {md} vs {ref["dice512box"]}')
                img=(x[0].cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
                raw=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
                label=raw.copy();label[truth]=(0,255,255)
                panel=np.concatenate([raw,label,overlay(img,truth,pred),overlay(img,truth,mp)],axis=1)
                cv2.imwrite(str(args.out/'panels'/(row['image_id']+'.png')),panel)
            if len(recs)%50==0: print(len(recs),flush=True)
    with (args.out/'unet_geometry.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(recs[0]));w.writeheader();w.writerows(recs)
    differences=[abs(r['dice']-r['reference_dice']) for r in recs]
    summary={'count':len(recs),'mean_dice':float(np.mean([r['dice'] for r in recs])),
        'max_abs_dice_difference_to_recorded':max(differences),
        'mean_abs_dice_difference_to_recorded':float(np.mean(differences)),
        'elapsed_seconds':time.monotonic()-start,'gpu_peak_gib':torch.cuda.max_memory_allocated()/2**30}
    (args.out/'run.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
