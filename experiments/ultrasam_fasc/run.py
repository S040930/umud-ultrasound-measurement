#!/usr/bin/env python3
"""Explicit offline-only experiment entry points; nothing runs on import."""
import argparse
import json
import math
import os
import random
import resource
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data import Images, rows, gray, target, sha
from models import build, initialize, set_stage, groups
from evaluation import pixels, geometry, compare, development_candidate


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def loss(z,y):
    p=z.float().sigmoid(); y=y.float(); dims=(1,2,3)
    return F.binary_cross_entropy_with_logits(z.float(),y)+(1-(2*(p*y).sum(dims)+1)/(p.sum(dims)+y.sum(dims)+1)).mean()


def loader(root,rr,train,arm):
    return DataLoader(Images(root,rr,train),batch_size=(8 if arm=='B0' else 2) if train else 1,
                      shuffle=train,num_workers=4,pin_memory=True,persistent_workers=True)


def lr_at(step,total,steps_epoch,encoder):
    start=3*steps_epoch
    if encoder:
        if step<start:return 0.
        if step<start+steps_epoch:return (step-start+1)/steps_epoch
        fraction=(step-start-steps_epoch)/max(total-start-steps_epoch-1,1)
    else:
        if step<start:return (step+1)/start
        fraction=(step-start)/max(total-start-1,1)
    return .1+.9*(1+math.cos(math.pi*fraction))/2


def checkpoint(path,model,arm,epoch,optimizer=None):
    torch.save(dict(state=model.state_dict(),arm=arm,epoch=epoch,
                    optimizer=optimizer.state_dict() if optimizer else None),path)


def restore(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=build(ck['arm']); m.load_state_dict(ck['state'],strict=True)
    return m.cuda().eval(),ck


@torch.inference_mode()
def validation(model,dl):
    model.eval(); total=0.; n=0
    for x,y,_ in dl:
        x,y=x.cuda(),y.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x)
        total+=loss(z,y).item()*len(x); n+=len(x)
    return total/n


def train(a,rr):
    model=build(a.arm); report=initialize(model,a.arm,a.weights)
    model.cuda(); opt=torch.optim.AdamW(groups(model,a.arm),betas=(.9,.999),eps=1e-8)
    tr=loader(a.root,[r for r in rr if r['split']=='train'],True,a.arm)
    va=loader(a.root,[r for r in rr if r['split']=='validation'],False,a.arm)
    accum=1 if a.arm=='B0' else 4; updates=math.ceil(len(tr)/accum); step=0; best=float('inf')
    report['source_sha256']=sha(a.weights)
    write(a.out/'weight_loading.json',report)
    baseline = json.loads((a.baseline/'per_image.json').read_text()) if a.arm == 'U1' else None
    selection = dict(checkpoint=None, partial_proxy=None,
                     status='no_eligible_checkpoint', basis='paired B0 development evaluation; selection bias applies')
    if a.arm == 'U1':
        info=json.loads((a.baseline/'evaluation.json').read_text())
        if info['arm'] != 'B0' or info['epoch'] != 40 or info['count'] != 418:
            raise ValueError('U1 development reference must be the completed B0 epoch40 evaluation')
        # Verify all caches and baseline pairing before spending time on training.
        for r,b in zip([r for r in rr if r['split']=='validation'], baseline):
            if r['image_id'] != b['image_id'] or sha(a.apo_maps/(r['image_id']+'.npz')) != b['apo_sha256']:
                raise ValueError('U1 baseline IDs/APO cache mismatch')
        if len(baseline) != 418: raise ValueError('Incomplete B0 development reference')
    for epoch in range(1,41):
        begin=time.monotonic(); torch.cuda.reset_peak_memory_stats(); set_stage(model,a.arm,epoch)
        opt.zero_grad(set_to_none=True); total=0.; n=0
        for i,(x,y,_) in enumerate(tr):
            x,y=x.cuda(),y.cuda(); 
            # Weight uneven final microbatches by actual sample count.
            remaining=len(tr.dataset)-(i//accum)*accum*tr.batch_size
            window_samples=min(accum*tr.batch_size,remaining)
            with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x)
            l=loss(z,y); (l*len(x)/window_samples).backward()
            total+=l.item()*len(x); n+=len(x)
            if (i+1)%accum==0 or i+1==len(tr):
                for g in opt.param_groups:g['lr']=g['peak']*lr_at(step,40*updates,updates,g['encoder'])
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step(); opt.zero_grad(set_to_none=True); step+=1
        vl=validation(model,va)
        if not math.isfinite(vl):raise ValueError('Nonfinite validation loss')
        if vl<best: best=vl; checkpoint(a.out/'best_loss.pt',model,a.arm,epoch)
        if epoch in (10,20,30,40):checkpoint(a.out/f'epoch_{epoch:02}.pt',model,a.arm,epoch)
        checkpoint(a.out/'last.pt',model,a.arm,epoch,opt)
        log=dict(epoch=epoch,train_loss=total/n,val_loss=vl,seconds=time.monotonic()-begin,
                 cuda_allocated=torch.cuda.max_memory_allocated(),cuda_reserved=torch.cuda.max_memory_reserved(),
                 main_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 pss_kib=pss(),optimizer_steps=step)
        with (a.out/'history.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        print(json.dumps(log),flush=True)
        if a.arm == 'U1' and epoch >= 8 and epoch % 2 == 0:
            development_start=time.monotonic()
            folder=a.out/f'development_epoch_{epoch:02}'
            folder.mkdir(exist_ok=False)
            records=evaluation_records(model,a,rr,folder,save_probabilities=False)
            result=development_candidate(baseline,records)
            result.update(seconds=time.monotonic()-development_start,
                          cuda_peak=torch.cuda.max_memory_allocated(),pss_kib=pss())
            write(folder/'metrics.json',result)
            checkpoint(a.out/f'epoch_{epoch:02}.pt',model,a.arm,epoch)
            if result['eligible'] and (selection['partial_proxy'] is None or result['partial_proxy'] < selection['partial_proxy']):
                checkpoint(a.out/'best_proxy.pt',model,a.arm,epoch)
                selection.update(checkpoint='best_proxy.pt', epoch=epoch,
                                 partial_proxy=result['partial_proxy'],status='development_candidate')
            write(a.out/'selection.json',selection)
            print(json.dumps(dict(epoch=epoch,development=result,selection=selection)),flush=True)
    write(a.out/'complete.json',selection if a.arm == 'U1' else {'primary':'epoch_40.pt'})


def pss():
    # Linux process-tree PSS avoids double-counting shared loader memory.
    result=0
    for path in Path('/proc').glob('[0-9]*/smaps_rollup'):
        try:
            pid=int(path.parent.name); parent=pid
            while parent not in (0,os.getpid()):
                status=Path(f'/proc/{parent}/status').read_text()
                parent=int(next(s.split()[1] for s in status.splitlines() if s.startswith('PPid:')))
            if parent==os.getpid():
                result+=sum(int(s.split()[1]) for s in path.read_text().splitlines() if s.startswith('Pss:'))
        except (OSError,StopIteration,ValueError):pass
    return result


@torch.inference_mode()
def evaluation_records(m,a,rr,out,save_probabilities=True):
    m.eval(); records=[]; apo_source=sha(a.apo_checkpoint)
    for r in [r for r in rr if r['split']=='validation']:
        x,_,_=Images(a.root,[r])[0]
        with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[None].cuda()).float().sigmoid()[0,0].cpu().numpy()
        y=target(a.root/r['mask_path']); p512=cv2.resize(p,(512,512),interpolation=cv2.INTER_LINEAR)
        ap=a.apo_maps/(r['image_id']+'.npz')
        with np.load(ap) as z:
            if str(z['source_sha256'].item())!=apo_source:raise ValueError('APO provenance mismatch')
            apo=cv2.resize(z['apo'].astype(np.float32),(512,512),interpolation=cv2.INTER_LINEAR)
        row=dict(image_id=r['image_id'],component_id=r['component_id'],apo_sha256=sha(ap),**pixels(p,y))
        row.update({'canonical_'+k:v for k,v in pixels(p512,target(a.root/r['mask_path'],(512,512))).items()})
        row.update(geometry(apo,p512,target(a.root/r['mask_path'],(512,512))))
        records.append(row)
        if save_probabilities: np.save(out/(r['image_id']+'.npy'),p.astype(np.float16))
    write(out/'per_image.json',records)
    return records


@torch.inference_mode()
def evaluate(a,rr):
    m,ck=restore(a.checkpoint)
    records=evaluation_records(m,a,rr,a.out)
    write(a.out/'evaluation.json',dict(arm=ck['arm'],epoch=ck['epoch'],checkpoint_sha256=sha(a.checkpoint),count=len(records)))


@torch.inference_mode()
def export(a):
    fasc,ck=restore(a.checkpoint)
    import segmentation_models_pytorch as smp
    c=torch.load(a.apo_checkpoint,map_location='cpu',weights_only=True)
    if c['encoder']!='efficientnet-b4' or tuple(c['size'])!=(512,768):raise ValueError('Expected full-width B4 APO')
    apo=smp.Unet(c['encoder'],encoder_weights=None,in_channels=1,classes=1,decoder_attention_type=c.get('attn'))
    apo.load_state_dict(c['state'],strict=True); apo.cuda().eval()
    files=sorted(p for p in a.images.iterdir() if p.suffix.lower() in ('.png','.tif','.tiff'))
    if not files:raise ValueError('No input images')
    for f in files:
        im=gray(f); x=torch.from_numpy(cv2.resize(im,(768,512),interpolation=cv2.INTER_AREA).astype(np.float32)/255)[None,None].cuda()
        # FP32 APO is invariant to which FASC model is exported.
        pa=apo(x).float().sigmoid()[0,0].cpu().numpy()
        with torch.autocast('cuda',dtype=torch.bfloat16):pf=fasc(x).float().sigmoid()[0,0].cpu().numpy()
        np.savez_compressed(a.out/(f.name+'.npz'),apo=pa.astype(np.float16),fasc=pf.astype(np.float16),
                            shape=np.array(im.shape),source_sha256=np.array(sha(a.apo_checkpoint)))
    write(a.out/'export.json',dict(epoch=ck['epoch'],fasc_sha256=sha(a.checkpoint),apo_sha256=sha(a.apo_checkpoint),count=len(files)))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('command',choices=['check','train','evaluate','export','compare'])
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--arm',choices=['B0','U0','U1']); ap.add_argument('--weights',type=Path);ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--apo-checkpoint',type=Path);ap.add_argument('--apo-maps',type=Path);ap.add_argument('--images',type=Path)
    ap.add_argument('--baseline',type=Path);ap.add_argument('--candidate',type=Path)
    a=ap.parse_args()
    needed={'train':['arm','weights'],'check':['arm','weights'],'evaluate':['checkpoint','apo_checkpoint','apo_maps'],
            'export':['checkpoint','apo_checkpoint','images'],'compare':['baseline','candidate']}[a.command]
    for key in needed:
        if getattr(a,key) is None:ap.error(f'--{key.replace("_","-")} required')
    if a.command == 'train' and a.arm == 'U1':
        for key in ('baseline','apo_maps','apo_checkpoint'):
            if getattr(a,key) is None:ap.error(f'U1 training requires --{key.replace("_","-")}')
    a.out.mkdir(parents=True,exist_ok=False)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4);cv2.setNumThreads(0)
    os.environ['HF_HUB_OFFLINE']='1'
    write(a.out/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    if a.arm == 'U1':
        write(a.out/'protocol.json',dict(arm='U1',seed=42,input_hw=[512,768],epochs=40,
              physical_batch=2,accumulation=4,precision='bf16; FP32 loss',
              projection_channels=128,fusion_channels=256,decoder_channels=[128,64,32,16],
              decoder_strides=[8,4,2,1],shallow_channels=[32,64,128],
              encoder_trainable_blocks=[5,6,7,8,9,10,11,12],
              encoder_peak_lr={'blocks_5_8':5e-6,'blocks_9_12':1e-5},decoder_peak_lr=2e-4,
              frozen_encoder_epochs=3,encoder_warmup_epochs=1,lr_min_fraction=.1,
              loss='BCEWithLogits + per-image soft Dice; smooth=1',
              development_evaluation_epochs=list(range(8,41,2)),
              selection='lowest partial PA/FL proxy among structurally eligible B0-paired checkpoints',
              limitations='Development selection bias; no automatic deployment or submission'))
    (a.out/'environment.txt').write_text(subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True))
    try:
        if a.command=='compare':
            b=json.loads((a.baseline/'per_image.json').read_text());u=json.loads((a.candidate/'per_image.json').read_text())
            for path,arm in [(a.baseline,'B0'),(a.candidate,'U0')]:
                info=json.loads((path/'evaluation.json').read_text())
                if info['arm']!=arm or info['epoch']!=40 or info['count']!=418:raise ValueError('Primary comparison requires all epoch-40 records')
            write(a.out/'comparison.json',compare(b,u));return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA bf16 required')
        if a.command=='export':export(a);return
        rr=rows(a.root)
        if a.command=='train':train(a,rr)
        elif a.command=='evaluate':evaluate(a,rr)
        else:
            m=build(a.arm); report=initialize(m,a.arm,a.weights);m.cuda()
            x,y,_=Images(a.root,[r for r in rr if r['split']=='train'][:1])[0]
            set_stage(m,a.arm,4)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=m(x[None].cuda())
            if tuple(z.shape)!=(1,1,512,768):raise ValueError('Output shape')
            loss(z,y[None].cuda()).backward()
            for p in m.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():raise ValueError('Nonfinite gradient')
            for p in m.encoder.parameters():
                if not p.requires_grad and p.grad is not None:raise ValueError('Frozen gradient')
                if p.requires_grad and p.grad is None:raise ValueError('Trainable encoder parameter has no gradient')
            # Verify frozen warmup, then profile 100 optimizer updates without saving weights.
            m.zero_grad(set_to_none=True); set_stage(m,a.arm,1)
            if any(p.requires_grad for p in m.encoder.parameters()):raise ValueError('Warmup encoder trainable')
            set_stage(m,a.arm,4)
            tr=loader(a.root,[r for r in rr if r['split']=='train'],True,a.arm)
            va=loader(a.root,[r for r in rr if r['split']=='validation'],False,a.arm)
            opt=torch.optim.AdamW(groups(m,a.arm),betas=(.9,.999),eps=1e-8)
            for g in opt.param_groups:g['lr']=g['peak']
            iterator=iter(tr); accum=1 if a.arm=='B0' else 4
            begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
            for step in range(100):
                opt.zero_grad(set_to_none=True)
                for micro in range(accum):
                    try:xx,yy,_=next(iterator)
                    except StopIteration:iterator=iter(tr);xx,yy,_=next(iterator)
                    with torch.autocast('cuda',dtype=torch.bfloat16):zz=m(xx.cuda())
                    (loss(zz,yy.cuda())/accum).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            torch.cuda.synchronize()
            report.update(profile_updates=100,seconds=time.monotonic()-begin,
                          cuda_peak=torch.cuda.max_memory_allocated(),pss_kib=pss(),validation_loss=validation(m,va),
                          source_sha256=sha(a.weights))
            m.eval()
            with torch.inference_mode():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    first=m(x[None].cuda()).float();second=m(x[None].cuda()).float()
            report['repeat_max_abs']=float((first-second).abs().max())
            write(a.out/'check.json',report)
    except Exception as e:
        write(a.out/'failure.json',dict(type=type(e).__name__,message=str(e)));raise

if __name__=='__main__':main()
