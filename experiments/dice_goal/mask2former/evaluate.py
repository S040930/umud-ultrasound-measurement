#!/usr/bin/env python3
"""Re-evaluate an existing Mask2Former checkpoint on the audited split."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from train import Images, MODEL, REVISION, WEIGHT_SHA256, audit, evaluate, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--baseline-dir', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    with args.manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    audit(rows, args.root, args.manifest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    torch.backends.cudnn.benchmark = True
    if sha256(args.model_dir / 'pytorch_model.bin') != WEIGHT_SHA256:
        raise ValueError('Pretrained checkpoint SHA-256 mismatch')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['model'] != MODEL or config['revision'] != REVISION:
        raise ValueError('Checkpoint uses an unexpected pretrained model revision')
    if config['model_config_sha256'] != sha256(args.model_dir / 'config.json') or config['processor_config_sha256'] != sha256(args.model_dir / 'preprocessor_config.json'):
        raise ValueError('Model or processor config does not match training')
    task = config['task']
    val = [r for r in rows if r['task']==task and r['kept']=='1' and r['split']=='validation']
    baseline = args.baseline_dir / ('eval_apo_b4_cont_best.csv' if task=='apo' else 'eval_fasc_box_best_canon.csv')
    if not baseline.exists():
        raise FileNotFoundError(baseline)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'failure_panels').mkdir()
    processor = Mask2FormerImageProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_dir, local_files_only=True, num_labels=2, ignore_mismatched_sizes=True, use_safetensors=False).cuda()
    model.load_state_dict(checkpoint['state'])
    mean = torch.tensor(processor.image_mean, device='cuda').view(1,3,1,1)
    std = torch.tensor(processor.image_std, device='cuda').view(1,3,1,1)
    loader = DataLoader(Images(args.root,val,task,False), batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)
    score = evaluate(model, loader, 'cuda', mean, std, val, args.root, baseline, args.out, True)
    result = {'task':task, 'checkpoint':str(args.checkpoint), 'epoch':checkpoint['epoch'], 'dice512box':score}
    (args.out / 'checkpoint.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
