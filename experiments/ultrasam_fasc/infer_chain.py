"""Reconstruct validation probabilities from existing checkpoints; no training."""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from data import Images, rows, sha
from run import restore, pss


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--audit-script',type=Path,default=Path(__file__).with_name('audit_chain.py'))
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    os.environ['HF_HUB_OFFLINE']='1'
    torch.set_num_threads(4);cv2.setNumThreads(0);torch.manual_seed(42)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA bf16 is required to reproduce the experiment')
    rr=[r for r in rows(a.root) if r['split']=='validation']
    assets=[('B0_e40',a.runs/'b0/epoch_40.pt'),
            ('U1_e14',a.runs/'u1_task_v1/epoch_14.pt'),
            ('U1_e22',a.runs/'u1_task_v1/epoch_22.pt'),
            ('U1_e40',a.runs/'u1_task_v1/epoch_40.pt')]
    metadata=[];begin=time.monotonic()
    for name,path in assets:
        folder=a.out/name;folder.mkdir(exist_ok=False)
        model,checkpoint=restore(path);start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for r in rr:
            x,_,_=Images(a.root,[r])[0]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x[None].cuda())
            p=logits.float().sigmoid()[0,0].cpu().numpy()
            if p.shape!=(512,768) or not np.isfinite(p).all():raise ValueError('Invalid output')
            np.save(folder/(r['image_id']+'.npy'),p)  # FP32 avoids cache threshold rounding.
        item=dict(name=name,arm=checkpoint['arm'],epoch=checkpoint['epoch'],images=len(rr),
                  checkpoint=str(path),checkpoint_sha256=sha(path),seconds=time.monotonic()-start,
                  cuda_peak=torch.cuda.max_memory_allocated(),pss_kib=pss())
        metadata.append(item);print(json.dumps(item),flush=True)
        del model,checkpoint,logits,x,p;torch.cuda.empty_cache()
    (a.out/'inference.json').write_text(json.dumps(dict(runs=metadata,seconds=time.monotonic()-begin),indent=2)+'\n')
    command=[sys.executable,str(a.audit_script),'--root',str(a.root),
             '--apo-maps',str(a.runs/'apo_validation'),'--out',str(a.out/'stages')]
    for name,_ in assets:command.extend(['--probabilities',f'{name}={a.out/name}'])
    subprocess.run(command,check=True)


if __name__=='__main__':main()
