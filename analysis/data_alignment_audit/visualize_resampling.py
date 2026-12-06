"""Visualize same masks at the model grid. One mask at a time; <30 s, <1 GiB RAM."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
meta={(r['task'],r['image_id']):r for r in csv.DictReader((ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv').open())}
rows=list(csv.DictReader((OUT/'resampling_per_image.csv').open())); f=[r for r in rows if r['task']=='fasc']
# Show three substantially different source dimensions, deterministically choose worst overlap within each.
groups=[(1152,864),(1340,810),(996,556),(800,652)]
chosen=[min((r for r in f if (int(r['mask_width']),int(r['mask_height']))==g),key=lambda r:float(r['nearest_dice'])) for g in groups]
canvas=Image.new('RGB',(1536,4*550),'white'); d=ImageDraw.Draw(canvas)
for i,r in enumerate(chosen):
 record=meta[(r['task'],r['image_id'])]
 with Image.open(ROOT/record['image_path']) as im: a=np.asarray(im.convert('L').resize((512,512),Image.Resampling.BILINEAR))
 with Image.open(ROOT/record['mask_path']) as im:
  im=im.convert('L'); box=np.asarray(im.resize((512,512),Image.Resampling.BOX));near=np.asarray(im.resize((512,512),Image.Resampling.NEAREST)); current=box>0 if im.width>512 or im.height>512 else near>127; near=near>127
 for j,mask in enumerate((current,near)):
  rgb=np.repeat(a[:,:,None],3,axis=2); rgb[mask]=(rgb[mask]*.3+np.array([255,0,0])*.7).astype('uint8');canvas.paste(Image.fromarray(rgb),(j*512,i*550+32))
 diff=np.zeros((512,512,3),dtype=np.uint8);diff[current & near]=[220,220,220]; diff[current & ~near]=[255,50,50];diff[near & ~current]=[50,150,255];canvas.paste(Image.fromarray(diff),(1024,i*550+32))
 d.text((4,i*550+4),f"{r['image_id']}  source mask {r['mask_width']}x{r['mask_height']}  overlap Dice {float(r['nearest_dice']):.3f}  |  current BOX > 0",fill='black')
 d.text((520,i*550+4),'nearest > 127',fill='black');d.text((1030,i*550+4),'white=both  red=current only  blue=nearest only',fill='black')
canvas.save(OUT/'fasc_resampling_examples.png')
