"""Make deterministic inspection panels; original labels are never modified."""
import csv,sys
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'experiments/preprocessing'));from run import mask_array
records={(r['task'],r['image_id']):r for r in csv.DictReader((ROOT/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv').open())}
rows=[r for r in csv.DictReader((OUT/'texture_alignment_per_image.csv').open()) if abs(int(r['vertical_best_shift']))>=2]
canvas=Image.new('RGB',(1024,len(rows)*280),'white');d=ImageDraw.Draw(canvas)
for i,row in enumerate(rows):
 r=records[(row['task'],row['image_id'])]
 with Image.open(ROOT/r['image_path']) as im: im=im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
 y=mask_array(ROOT/r['mask_path'],(512,512))>0;alpha=Image.fromarray(np.uint8(y)*180);overlay=im.copy();overlay.paste((255,0,0),mask=alpha)
 canvas.paste(im.resize((256,256)),(0,i*280+20));canvas.paste(overlay.resize((256,256)),(260,i*280+20))
 d.text((0,i*280+3),f"{row['task']} {row['image_id']} best vertical shift {row['vertical_best_shift']} px",fill='black')
canvas.crop((0,0,516,len(rows)*280)).save(OUT/'alignment_outliers.jpg',quality=92)
print('rows',len(rows))
