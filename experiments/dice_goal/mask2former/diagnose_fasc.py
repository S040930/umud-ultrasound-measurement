#!/usr/bin/env python3
"""Per-image geometry diagnostics on fixed Fasc predictions; no threshold fitting."""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch.utils.data import DataLoader
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from train import Images, audit, normalized, semantic_scores


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'manifest', 'model-dir', 'checkpoint', 'thin-script', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location('geometry', a.thin_script)
    geometry = importlib.util.module_from_spec(spec); spec.loader.exec_module(geometry)
    rows = list(csv.DictReader(a.manifest.open())); audit(rows, a.root, a.manifest)
    rows = [r for r in rows if r['task'] == 'fasc' and r['kept'] == '1' and r['split'] == 'validation']
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(a.model_dir, local_files_only=True, num_labels=2, ignore_mismatched_sizes=True, use_safetensors=False).cuda()
    model.load_state_dict(ck['state']); model.eval(); torch.backends.cudnn.benchmark = True
    processor = Mask2FormerImageProcessor.from_pretrained(a.model_dir, local_files_only=True)
    mean = torch.tensor(processor.image_mean, device='cuda').view(1,3,1,1)
    std = torch.tensor(processor.image_std, device='cuda').view(1,3,1,1)
    loader = DataLoader(Images(a.root, rows, 'fasc', False), batch_size=1, num_workers=4)
    records = []
    with torch.inference_mode():
        for x, gt, idx in loader:
            x=x.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out=model(pixel_values=normalized(x, mean, std))
            pred=F.interpolate(semantic_scores(out,x.shape[-2:]),size=(512,512),mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy().astype(bool)
            truth=gt[0].numpy().astype(bool); row=rows[int(idx[0])]
            n=int(truth.sum()); m=int(pred.sum()); tp=int((truth & pred).sum())
            dp=ndi.distance_transform_edt(~pred) if m else np.full(truth.shape,np.inf)
            dg=ndi.distance_transform_edt(~truth) if n else np.full(truth.shape,np.inf)
            gs=geometry.thin(truth); ps=geometry.thin(pred)
            structure=np.ones((3,3),dtype=np.uint8)
            labels,count=ndi.label(truth,structure=structure)
            sizes=np.bincount(labels.ravel(),minlength=count+1)[1:]
            near=ndi.maximum_filter(pred.astype(np.uint8),size=5).astype(bool)
            hits=np.bincount(labels[near & truth],minlength=count+1)[1:]
            rec={'image_id':row['image_id'],'group_id':row['group_id'],'component_id':row['component_id'],
                 'dice':(2*tp+1)/(m+n+1),'truth_pixels':n,'pred_pixels':m,'tp':tp,'fn':n-tp,'fp':m-tp,
                 'recall':tp/n if n else None,'precision':tp/m if m else None,
                 'truth_within_1px':float((dp[truth]<=1).mean()) if n else None,
                 'truth_within_2px':float((dp[truth]<=2).mean()) if n else None,
                 'pred_within_2px':float((dg[pred]<=2).mean()) if m else None,
                 'truth_distance_median':float(np.median(dp[truth])) if n and m else None,
                 'truth_distance_p90':float(np.quantile(dp[truth],.9)) if n and m else None,
                 'truth_width_proxy':n/int(gs.sum()) if gs.any() else None,
                 'pred_width_proxy':m/int(ps.sum()) if ps.any() else None,
                 'truth_components':count,'missed_components_2px':int((hits==0).sum()),
                 'missed_component_pixel_fraction':float(sizes[hits==0].sum()/n) if n else None}
            records.append(rec)
            if len(records)%50==0: print(len(records),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)


if __name__=='__main__': main()
