"""Audited streaming data and one shared native-mask resampling rule."""
import csv
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MANIFEST = 'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
DIGEST = '4f650425d40200ccff8300a95adfb16fd472af3d1e69ed873e65078ecc0d12c4'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def rows(root):
    path=root/MANIFEST
    if sha(path)!=DIGEST: raise ValueError('Manifest digest mismatch')
    with path.open() as f: result=[r for r in csv.DictReader(f) if r['task']=='fasc' and r['kept']=='1']
    tr=[r for r in result if r['split']=='train']; va=[r for r in result if r['split']=='validation']
    if (len(tr),len(va))!=(1673,418): raise ValueError('Unexpected counts')
    for key in ('image_id','group_id','component_id','decoded_gray_sha256'):
        if {r[key] for r in tr}&{r[key] for r in va}: raise ValueError(f'Cross split {key}')
    for r in result:
        for kind in ('image','mask'):
            if sha(root/r[f'{kind}_path'])!=r[f'{kind}_sha256']: raise ValueError(f'Hash mismatch {r}')
    return result


def gray(path):
    x=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if x is None: raise ValueError(f'Unreadable image: {path}')
    return x


def target(path, hw=(512,768)):
    with Image.open(path) as im:
        big=im.height>hw[0] or im.width>hw[1]
        a=np.array(im.convert('L').resize((hw[1],hw[0]),
                   Image.Resampling.BOX if big else Image.Resampling.NEAREST))
    return (a>(0 if big else 127)).astype(np.float32)


class Images(Dataset):
    def __init__(self,root,records,training=False): self.root,self.records,self.training=root,records,training
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]
        x=cv2.resize(gray(self.root/r['image_path']),(768,512),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        y=target(self.root/r['mask_path'])
        if self.training:
            if torch.rand(())<.5: x,y=x[:,::-1],y[:,::-1]
            gamma=.9+.2*torch.rand(()).item(); gain=.9+.2*torch.rand(()).item()
            x=np.clip(x**gamma*gain,0,1)
        return torch.from_numpy(x.copy())[None],torch.from_numpy(y.copy())[None],i
