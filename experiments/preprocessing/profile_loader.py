"""Compare streamed data-loader speeds; does not train a model or modify data."""
import csv,random,sys,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Subset
from run import Masks,SIZES
root=Path(sys.argv[1]); manifest=root/'analysis/data_alignment_audit/proposed_similarity_split_090_v2.csv'
rows=[r for r in csv.DictReader(manifest.open()) if r['task']=='fasc' and r['split']=='train'][:400]
for workers in (0,4):
 random.seed(42);torch.manual_seed(42);torch.set_num_threads(1)
 dataset=Masks(rows,root,SIZES['square512'],True);loader=DataLoader(dataset,batch_size=4,num_workers=workers,shuffle=False,pin_memory=False)
 start=time.perf_counter();count=0
 for x,y in loader: count+=len(x)
 elapsed=time.perf_counter()-start
 print(f'workers={workers} images={count} seconds={elapsed:.2f} images_per_second={count/elapsed:.2f}',flush=True)
