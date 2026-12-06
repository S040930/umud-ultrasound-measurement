#!/usr/bin/env python3
"""Single-task Mask2Former experiment; streams the audited native images."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import resource
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch.utils.data import Dataset, DataLoader
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

MODEL = 'facebook/mask2former-swin-tiny-ade-semantic'
REVISION = 'c8cf1b5e823aee214d937d0d001c1850ba44ef6a'
WEIGHT_SHA256 = '97bb47771b1f679d0d8b2de75f2d48ce8ad53a60ab56d489c792d48ccb044500'
MANIFEST_SHA256 = '4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4'
BASELINES = {'apo': 0.8479, 'fasc': 0.4585}
TARGETS = {'apo': 0.85, 'fasc': 0.45}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def target(mask, shape):
    h, w = shape
    big = mask.shape[1] > w or mask.shape[0] > h
    # Match build_clean_prep.py for the training grid.
    a = cv2.resize((mask > 127).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    return (a > (0 if big else 0.5)).astype(np.uint8)


def canonical_target(mask):
    big = mask.shape[1] > 512 or mask.shape[0] > 512
    mode = cv2.INTER_AREA if big else cv2.INTER_NEAREST
    return cv2.resize(mask, (512, 512), interpolation=mode) > (0 if big else 127)


def augment(x, y, patch):
    # Equivalent to train_native.aug(..., strong=False), without loading full arrays.
    rng = np.random.default_rng(int(torch.randint(0, 2**32, ()).item()))
    H, W = x.shape
    ph, pw = patch
    s = rng.uniform(0.9, 1.12)
    ch, cw = min(H, round(ph*s)), min(W, round(pw*s))
    y0, x0 = rng.integers(0, H-ch+1), rng.integers(0, W-cw+1)
    x, y = x[y0:y0+ch, x0:x0+cw], y[y0:y0+ch, x0:x0+cw]
    matrix = cv2.getRotationMatrix2D((cw/2, ch/2), rng.uniform(-8, 8), 1.0)
    x = cv2.warpAffine(x, matrix, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    y = cv2.warpAffine(y.astype(np.float32), matrix, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101) > 0.5
    if (ch, cw) != patch:
        x = cv2.resize(x, (pw, ph), interpolation=cv2.INTER_AREA)
        y = cv2.resize(y.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA) > 0.5
    if rng.random() < .5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x.astype(np.float32)/255
    x = np.clip(x**rng.uniform(.6, 1.6)*rng.uniform(.7, 1.3)+rng.uniform(-.12, .12), 0, 1)
    if rng.random() < .3:
        x = np.clip(x*rng.normal(1, .08, x.shape).astype(np.float32), 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.uint8)


def masks_and_labels(y):
    labels = np.unique(y)
    masks = np.stack([y == value for value in labels]).astype(np.float32)
    return torch.from_numpy(masks), torch.tensor(labels, dtype=torch.long)


class Images(Dataset):
    def __init__(self, root, rows, task, training):
        self.root, self.rows, self.task, self.training = root, rows, task, training
        self.patch = (512, 704) if task == 'apo' else (448, 672)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(self.root / row['image_path'])
        mask = read_image(self.root / row['mask_path'])
        if self.training:
            x = cv2.resize(image, (768, 512), interpolation=cv2.INTER_AREA)
            x, y = augment(x, target(mask, (512, 768)), self.patch)
            masks, labels = masks_and_labels(y)
            return torch.from_numpy(x), masks, labels
        size = (512, 768) if self.task == 'apo' else (512, 512)
        x = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        return torch.from_numpy(x), torch.from_numpy(canonical_target(mask).copy()), index


def collate_train(batch):
    xs, masks, labels = zip(*batch)
    return torch.stack(xs), list(masks), list(labels)


def normalized(x, mean, std):
    return (x[:, None].expand(-1, 3, -1, -1) - mean) / std


def semantic_scores(output, input_size):
    # Match HF semantic postprocessing: interpolate mask logits, sigmoid, then sum
    # query mask scores weighted by softmax class scores (excluding no-object).
    masks = F.interpolate(output.masks_queries_logits.float(), size=input_size, mode='bilinear', align_corners=False).sigmoid()
    classes = output.class_queries_logits.float().softmax(-1)[..., :-1]
    return torch.einsum('bqc,bqhw->bchw', classes, masks)


def dice(pred, gt):
    return ((2*(pred & gt).sum().item()+1)/(pred.sum().item()+gt.sum().item()+1))


def audit(rows, root, manifest):
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError('Unexpected manifest SHA-256')
    for task in ('apo', 'fasc'):
        selected = [r for r in rows if r['task'] == task and r['kept'] == '1']
        train = [r for r in selected if r['split'] == 'train']
        val = [r for r in selected if r['split'] == 'validation']
        if (len(train), len(val)) != {'apo': (838, 210), 'fasc': (1673, 418)}[task]:
            raise ValueError(f'Unexpected split counts for {task}')
        for field in ('image_id', 'group_id', 'component_id', 'decoded_gray_sha256'):
            if {r[field] for r in train} & {r[field] for r in val}:
                raise ValueError(f'{task}: {field} crosses split')
        for r in selected:
            for field in ('image', 'mask'):
                path = root / r[field+'_path']
                if sha256(path) != r[field+'_sha256']:
                    raise ValueError(f'Hash mismatch: {path}')
        print(f'audit {task}: {len(train)} train, {len(val)} validation; hashes verified', flush=True)


def task_is_apo(rows):
    return bool(rows) and rows[0]['task'] == 'apo'


def evaluate(model, loader, device, mean, std, rows, root, baseline_path, outdir, write):
    model.eval()
    records = []
    worst_panels = []
    baseline = {}
    if baseline_path and baseline_path.exists():
        with baseline_path.open(newline='') as f:
            baseline = {r['image_id']: float(r['dice512box']) for r in csv.DictReader(f)}
    with torch.inference_mode():
        for x, gt, index in loader:
            x, gt = x.to(device), gt.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(pixel_values=normalized(x, mean, std))
            scores = semantic_scores(output, x.shape[-2:])
            scores = F.interpolate(scores, size=(512, 512), mode='bilinear', align_corners=False)
            pred = scores.argmax(1).bool()[0]
            row = rows[int(index[0])]
            d = dice(pred, gt[0])
            item = {'image_id': row['image_id'], 'dice512box': d}
            if baseline:
                item['baseline_dice'] = baseline[row['image_id']]
                item['delta'] = d - item['baseline_dice']
            if write:
                native = read_image(root / row['mask_path'])
                item.update(mask_w=native.shape[1], mask_h=native.shape[0])
                prediction = pred.cpu().numpy()
                truth = gt[0].cpu().numpy()
                original = cv2.resize((x[0].cpu().numpy()*255).astype(np.uint8), (512, 512))
                original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
                prediction_panel = original.copy()
                prediction_panel[prediction] = (0.4*prediction_panel[prediction] + np.array([0, 0, 153])).clip(0,255)
                truth_panel = original.copy()
                truth_panel[truth] = (0.4*truth_panel[truth] + np.array([0, 153, 0])).clip(0,255)
                difference = np.stack([prediction & truth, truth & ~prediction, prediction & ~truth], axis=-1).astype(np.uint8)*255
                panel = np.concatenate([original, truth_panel, prediction_panel, difference], axis=1)
                worst_panels.append((d, row['image_id'], panel))
                worst_panels.sort(key=lambda entry: entry[0])
                del worst_panels[10:]
                if row['image_id'] in {'image_0908.tif', 'image_1044.tif', 'image_0917.tif', 'image_0980.tif'} and task_is_apo(rows):
                    cv2.imwrite(str(outdir / 'failure_panels' / (row['image_id'] + '.png')), panel)
            records.append(item)
    if baseline and set(baseline) != {r['image_id'] for r in records}:
        raise ValueError('Baseline IDs do not match validation IDs')
    score = float(np.mean([r['dice512box'] for r in records]))
    if write:
        for _, image_id, panel in worst_panels:
            cv2.imwrite(str(outdir / 'failure_panels' / (image_id + '.png')), panel)
        with (outdir / 'per_image.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        groups = defaultdict(list)
        for r in records:
            groups[f"{r['mask_w']}x{r['mask_h']}"].append(r['dice512box'])
        summary = {'dice512box': score, 'n': len(records), 'by_mask_size': {k: {'n': len(v), 'dice': float(np.mean(v))} for k,v in groups.items()}}
        if baseline:
            summary.update(baseline_mean=float(np.mean(list(baseline.values()))), paired_delta=float(np.mean([r['delta'] for r in records])))
        (outdir / 'evaluation.json').write_text(json.dumps(summary, indent=2))
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True, help='parent of umud-dataset')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--baseline-dir', type=Path, required=True)
    p.add_argument('--task', choices=['apo', 'fasc'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, help='local copy of the pinned model revision')
    p.add_argument('--batch', type=int, choices=[1,2,4], default=2)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--aux-weight', type=float, default=0.0, help='training-only pixel BCE auxiliary loss weight')
    p.add_argument('--foreground-sampling', action='store_true')
    args = p.parse_args()
    with args.manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    audit(rows, args.root, args.manifest)
    if args.audit_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'failure_panels').mkdir()
    start = time.monotonic()
    model_dir = args.model_dir or Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=['config.json', 'preprocessor_config.json', 'pytorch_model.bin']))
    actual_hash = sha256(model_dir / 'pytorch_model.bin')
    if actual_hash != WEIGHT_SHA256:
        raise ValueError('Pretrained checkpoint SHA-256 mismatch')
    processor = Mask2FormerImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_dir, local_files_only=True, num_labels=2, ignore_mismatched_sizes=True, use_safetensors=False).cuda()
    mean = torch.tensor(processor.image_mean, device='cuda').view(1,3,1,1)
    std = torch.tensor(processor.image_std, device='cuda').view(1,3,1,1)
    tr = [r for r in rows if r['task']==args.task and r['kept']=='1' and r['split']=='train']
    va = [r for r in rows if r['task']==args.task and r['kept']=='1' and r['split']=='validation']
    train_loader = DataLoader(Images(args.root,tr,args.task,True), batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate_train, pin_memory=True)
    val_loader = DataLoader(Images(args.root,va,args.task,False), batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)
    if args.aux_weight < 0 or (args.aux_weight and args.task != 'fasc'):
        raise ValueError('auxiliary supervision requires fasc and nonnegative weight')
    if args.foreground_sampling:
        if args.task != 'fasc' or args.aux_weight: raise ValueError('foreground sampling requires Fasc and no auxiliary head')
        from foreground_sampling import install
        install(model.criterion)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1234)
        aux_head = torch.nn.Conv2d(model.config.mask_feature_size, 1, 1).cuda() if args.aux_weight else None
    optimizer = torch.optim.AdamW(list(model.parameters()) + (list(aux_head.parameters()) if aux_head else []), lr=1e-4, weight_decay=1e-4)
    accum = 4//args.batch
    steps = math.ceil(len(train_loader)/accum)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=args.epochs*steps, pct_start=.1)
    config = {'task':args.task, 'model':MODEL, 'revision':REVISION, 'weight_sha256':actual_hash, 'model_config_sha256':sha256(model_dir / 'config.json'), 'processor_config_sha256':sha256(model_dir / 'preprocessor_config.json'), 'manifest_sha256':MANIFEST_SHA256, 'epochs':args.epochs, 'seed':0, 'batch':args.batch, 'accumulation':accum, 'gpu':torch.cuda.get_device_name(), 'total_vram':torch.cuda.get_device_properties(0).total_memory, 'torch':str(torch.__version__), 'image_mean':processor.image_mean, 'image_std':processor.image_std, 'lr':1e-4, 'weight_decay':1e-4}
    config['aux_weight'] = args.aux_weight
    config['foreground_sampling'] = args.foreground_sampling
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    baseline_name = 'eval_apo_b4_cont_best.csv' if args.task == 'apo' else 'eval_fasc_box_best_canon.csv'
    baseline_path = args.baseline_dir / baseline_name
    if not baseline_path.exists():
        raise FileNotFoundError(baseline_path)
    best = -1
    for epoch in range(args.epochs):
        model.train(); optimizer.zero_grad(set_to_none=True); losses=[]; t0=time.monotonic()
        for i, (x,masks,labels) in enumerate(train_loader):
            # Scale the final incomplete accumulation window by its actual size.
            window_start = (i//accum)*accum*args.batch
            window_samples = min(4, len(tr) - window_start)
            gpu_labels = [c.cuda() for c in labels]
            if args.foreground_sampling: model.criterion.sampling_class_labels = gpu_labels
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(pixel_values=normalized(x.cuda(non_blocking=True), mean, std), mask_labels=[m.cuda() for m in masks], class_labels=gpu_labels)
                loss = output.loss
                if aux_head is not None:
                    fg = torch.stack([m[c == 1].sum(0) if (c == 1).any() else torch.zeros_like(m[0]) for m,c in zip(masks,labels)]).cuda()
                    logits = F.interpolate(aux_head(output.pixel_decoder_last_hidden_state).float(), size=fg.shape[-2:], mode='bilinear', align_corners=False)[:,0]
                    loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(logits, fg)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch+1}, batch {i+1}')
            (loss * (x.shape[0]/window_samples)).backward(); losses.append(loss.item())
            if (i+1)%accum == 0 or i+1 == len(train_loader):
                if not torch.stack([torch.isfinite(v.grad).all() for g in optimizer.param_groups for v in g['params'] if v.grad is not None]).all().item():
                    raise RuntimeError('Nonfinite gradient')
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            if args.smoke and i+1 >= max(2, accum):
                break
        value = evaluate(model, val_loader, 'cuda', mean, std, va, args.root, baseline_path, args.out, False)
        stat = {'epoch':epoch+1, 'loss':float(np.mean(losses)), 'dice512box':value, 'epoch_seconds':time.monotonic()-t0, 'gpu_peak_gib':torch.cuda.max_memory_allocated()/2**30, 'rss_peak_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2}
        with (args.out / 'history.jsonl').open('a') as f: f.write(json.dumps(stat)+'\n')
        print(json.dumps(stat), flush=True)
        state = {'state':model.state_dict(), 'epoch':epoch+1, 'dice512box':value, 'config':config}
        if aux_head is not None: state['aux_state'] = aux_head.state_dict()
        torch.save(state, args.out / 'last.pt')
        if value > best:
            best = value; torch.save(state, args.out / 'best.pt')
        if args.smoke:
            break
    ck = torch.load(args.out / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(ck['state'])
    value = evaluate(model, val_loader, 'cuda', mean, std, va, args.root, baseline_path, args.out, True)
    result = {'task':args.task, 'best_epoch':ck['epoch'], 'dice512box':value, 'target':TARGETS[args.task], 'baseline':BASELINES[args.task], 'target_met':value>TARGETS[args.task], 'baseline_exceeded':value>BASELINES[args.task], 'elapsed_seconds':time.monotonic()-start, 'smoke':args.smoke}
    (args.out / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
