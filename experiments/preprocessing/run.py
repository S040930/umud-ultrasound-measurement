"""Controlled fixed-split input-size experiment; see README.md before use."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

MANIFEST_HASH = 'f377a371701cc0af546e59eebfdc1317af031f4080efbe2425a21523a26efc08'
SPLIT_HASHES = {'historical': MANIFEST_HASH, 'similarity090': '4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4'}
SIZES = {'square512': (512, 512), 'wide384x576': (576, 384), 'wide512x768': (768, 512)}  # PIL width, height
EVAL_SIZE = (512, 512)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def image_array(path, size, contrast='raw'):
    with Image.open(path) as im:
        gray = im.convert('L').resize(size, Image.Resampling.BILINEAR)
        if contrast == 'autocontrast':
            gray = ImageOps.autocontrast(gray, cutoff=1.0)
        elif contrast != 'raw':
            raise ValueError(f'Unknown contrast: {contrast}')
        return np.asarray(gray, dtype=np.float32) / 255.0


def mask_array(path, size):
    # Matches V4 at 512; apply same rule independently at each training grid.
    with Image.open(path) as im:
        mode = Image.Resampling.BOX if im.width > size[0] or im.height > size[1] else Image.Resampling.NEAREST
        a = np.asarray(im.convert('L').resize(size, mode))
        return (a > (0 if mode == Image.Resampling.BOX else 127)).astype(np.float32)


class Masks(Dataset):
    def __init__(self, rows, root, size, training, contrast='raw'):
        self.rows, self.root, self.size, self.training, self.contrast = rows, root, size, training, contrast
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        x = image_array(self.root / row['image_path'], self.size, self.contrast)
        y = mask_array(self.root / row['mask_path'], self.size if self.training else EVAL_SIZE)
        if self.training:
            if random.random() < .5:
                x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
            x = np.clip(x * random.uniform(.8, 1.2), 0, 1)
        return torch.from_numpy(x.copy())[None], torch.from_numpy(y.copy())[None]


def loss_fn(logits, y, loss='bce_dice'):
    p = logits.sigmoid()
    dice = (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
    if loss == 'focal_dice':
        pt = torch.where(y > 0.5, p, 1 - p)
        bce = bce * (1 - pt).square()
    elif loss != 'bce_dice':
        raise ValueError(f'Unknown loss: {loss}')
    return bce.mean() + 1 - dice.mean()


def evaluation_probabilities(logits):
    # V6 maps sigmoid probabilities, not logits, to the common evaluation grid.
    p = logits.sigmoid()
    if p.shape[-2:] != (512, 512):
        p = nn.functional.interpolate(p, size=(512, 512), mode='bilinear', align_corners=False)
    if not torch.isfinite(p).all():
        raise RuntimeError('Non-finite model probabilities')
    return p


def validate(model, loader, rows, device, probability_dir=None):
    model.eval(); records = []; index = 0
    if probability_dir is not None:
        probability_dir.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for x, y in loader:
            p = evaluation_probabilities(model(x.to(device,non_blocking=True))).cpu().numpy()[:, 0]
            truth = y.numpy()[:, 0] > 0
            for prob, target in zip(p, truth):
                row = rows[index]; index += 1
                pred = prob > .5
                tp = int((pred & target).sum()); ps = int(pred.sum()); ys = int(target.sum())
                records.append(dict(image_id=row['image_id'], group_id=row.get('component_id',row['group_id']),
                                    dice=(2*tp+1)/(ps+ys+1), precision=tp/max(ps,1),
                                    recall=tp/max(ys,1), tp=tp, fp=ps-tp, fn=ys-tp))
                if probability_dir is not None:
                    np.save(probability_dir / (Path(row['image_id']).stem + '.npy'), prob.astype(np.float16))
    if index != len(rows): raise RuntimeError('Validation row count mismatch')
    return records


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def write_csv(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Workspace containing umud-dataset')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', choices=SPLIT_HASHES, default='historical')
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--task', choices=['apo', 'fasc'], required=True)
    p.add_argument('--size', choices=list(SIZES), required=True)
    p.add_argument('--contrast', choices=['raw','autocontrast'], default='raw')
    p.add_argument('--loss', choices=['bce_dice','focal_dice'], default='bce_dice')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1: p.error('epochs and batch-size must be positive')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required; CPU production training is disabled.')
    if sha256(args.manifest) != SPLIT_HASHES[args.split]: raise ValueError('Unexpected manifest SHA-256 for requested split')
    if args.output.exists(): raise FileExistsError(args.output)
    with args.manifest.open(newline='') as f: all_rows = list(csv.DictReader(f))
    subsets = {name: [r for r in all_rows if r['task']==args.task and r['kept']=='1' and r['split']==name]
               for name in ('train','validation')}
    expected = ({'apo': (839,209), 'fasc': (1673,418)} if args.split=='historical' else {'apo': (838,210), 'fasc': (1673,418)})[args.task]
    if tuple(len(subsets[k]) for k in ('train','validation')) != expected: raise ValueError('Unexpected split counts')
    # Streaming verification includes both image and mask, including retained files only.
    started = time.perf_counter()
    for row in subsets['train'] + subsets['validation']:
        for col, digest in (('image_path','image_sha256'), ('mask_path','mask_sha256')):
            if sha256(args.root / row[col]) != row[digest]: raise ValueError(f'Input hash mismatch: {row[col]}')
    print(f'Validated {sum(map(len, subsets.values()))} image/mask pairs in {time.perf_counter()-started:.1f}s', flush=True)
    import segmentation_models_pytorch as smp
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda:0')
    train_loader=DataLoader(Masks(subsets['train'],args.root,SIZES[args.size],True,args.contrast),batch_size=args.batch_size,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True)
    val_loader=DataLoader(Masks(subsets['validation'],args.root,SIZES[args.size],False,args.contrast),batch_size=2,shuffle=False,num_workers=4,pin_memory=True,persistent_workers=True)
    model=smp.Unet('resnet34',encoder_weights='imagenet',in_channels=1,classes=1).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3,threshold=.001,threshold_mode='abs',min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda')
    args.output.mkdir(parents=True, exist_ok=False)
    from importlib.metadata import version
    config=dict(task=args.task,size=args.size,contrast=args.contrast,pil_size=SIZES[args.size],eval_size=EVAL_SIZE,seed=args.seed,
      epochs=args.epochs,batch_size=args.batch_size,data_loader_workers=4,split=args.split,manifest_sha256=SPLIT_HASHES[args.split],optimizer='Adam 1e-4',
      loss=args.loss,validation='FP32, probability bilinear to 512, threshold >0.5',
      python=sys.version,platform=platform.platform(),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,script_sha256=sha256(Path(__file__).resolve()),
      versions={p:version(p) for p in ('torch','torchvision','segmentation-models-pytorch','numpy','Pillow')})
    write_json(args.output/'config.json',config)
    best=-1.; reference=-1.; stale=0; history=[]
    for epoch in range(1,args.epochs+1):
        t=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); model.train(); total=0.; seen=0; updates=0
        for x,y in train_loader:
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16): logits=model(x)
            loss=loss_fn(logits.float(),y,args.loss)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            old_scale=scaler.get_scale(); scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            updates += int(scaler.get_scale() >= old_scale)
            total += float(loss.detach())*len(x); seen+=len(x)
        if updates==0: raise RuntimeError('All optimizer steps skipped')
        scores=validate(model,val_loader,subsets['validation'],device)
        score=float(np.mean([r['dice'] for r in scores])); lr=optimizer.param_groups[0]['lr']
        if score>best:
            best=score; torch.save(dict(state_dict=model.state_dict(),epoch=epoch,score=score,config=config),args.output/'best.tmp')
            os.replace(args.output/'best.tmp',args.output/'best.pt')
        if score>reference+.001: reference=score; stale=0
        else: stale+=1
        scheduler.step(score)
        row=dict(epoch=epoch,loss=total/seen,validation_dice=score,lr=lr,seconds=time.perf_counter()-t,
                 gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 updates=updates,stale=stale)
        history.append(row);write_csv(args.output/'history.csv',history);print(json.dumps(row),flush=True)
        if stale>=10: break
    checkpoint=torch.load(args.output/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    records=validate(model,val_loader,subsets['validation'],device,args.output/'probabilities')
    write_csv(args.output/'validation_per_image.csv',records)
    grouped={}
    for r in records: grouped.setdefault(r['group_id'],[]).append(r)
    group_rows=[dict(group_id=k,n=len(v),**{metric:float(np.mean([r[metric] for r in v])) for metric in ('dice','precision','recall')}) for k,v in sorted(grouped.items())]
    write_csv(args.output/'validation_per_group.csv',group_rows)
    write_json(args.output/'summary.json',dict(completed=True,best_epoch=checkpoint['epoch'],best_dice=best,
        image_mean={m:float(np.mean([r[m] for r in records])) for m in ('dice','precision','recall')},
        group_mean={m:float(np.mean([r[m] for r in group_rows])) for m in ('dice','precision','recall')},
        checkpoint_sha256=sha256(args.output/'best.pt')))


if __name__=='__main__': main()
