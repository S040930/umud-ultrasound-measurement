import csv, collections, json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
root=Path(__file__).resolve().parents[2]; out=Path(__file__).parent
rows=list(csv.DictReader(open(root/'notebooks/V5/local_analysis/hybrid_fasc_003/joint_split/manifest.csv')))
records=[]
for r in rows:
 try:
  with Image.open(root/r['image_path']) as a, Image.open(root/r['mask_path']) as b:
   w,h=a.size; mw,mh=b.size
  records.append(dict(task=r['task'],id=r['image_id'],split=r['split'],kept=r['kept'],image=r['image_path'],mask=r['mask_path'],w=w,h=h,mw=mw,mh=mh,ratio_diff=abs(w/h-mw/mh)/(w/h)))
 except Exception as e: print('ERROR',r['image_id'],e)
with open(out/'dimensions.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
for task in ('apo','fasc'):
 subset=[r for r in records if r['task']==task and r['kept']=='1']; val=[r for r in subset if r['split']=='validation']
 counts=collections.Counter((r['w'],r['h'],r['mw'],r['mh']) for r in subset)
 print(task,'kept',len(subset),'different',sum((r['w'],r['h'])!=(r['mw'],r['mh']) for r in subset),'aspect >1%',sum(r['ratio_diff']>.01 for r in subset),'top',counts.most_common(12))
 # sample validation across most common dimension groups; deterministic
 groups=collections.defaultdict(list)
 for r in val: groups[(r['w'],r['h'],r['mw'],r['mh'])].append(r)
 chosen=[]
 for key,group in sorted(groups.items(),key=lambda x:-len(x[1])):
  chosen.extend(sorted(group,key=lambda r:r['id'])[:2])
  if len(chosen)>=16:break
 chosen=chosen[:16]
 canvas=Image.new('RGB',(1200, len(chosen)*235),'white'); draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(chosen):
  with Image.open(root/r['image']) as im: im=im.convert('L'); raw=im.resize((384,216),Image.Resampling.BILINEAR)
  with Image.open(root/r['mask']) as mask:
   mask=mask.convert('L'); mode=Image.Resampling.BOX if mask.width>512 or mask.height>512 else Image.Resampling.NEAREST
   y=np.asarray(mask.resize((512,512),mode))>(0 if mode==Image.Resampling.BOX else 127)
  overlay=Image.fromarray(np.uint8(y)*255).resize((384,216),Image.Resampling.NEAREST)
  rgb=Image.merge('RGB',(raw,raw,raw)); tint=Image.new('RGB',rgb.size,(255,0,0)); rgb.paste(tint,mask=overlay.point(lambda x: int(x*.8)))
  square=im.resize((512,512),Image.Resampling.BILINEAR).resize((216,216)); square=Image.merge('RGB',(square,square,square)); m=Image.fromarray(np.uint8(y)*255).resize((216,216),Image.Resampling.NEAREST);square.paste(Image.new('RGB',square.size,(255,0,0)),mask=m.point(lambda x:int(x*.8)))
  y0=i*235;draw.text((3,y0),f"{r['id']} image {r['w']}x{r['h']} mask {r['mw']}x{r['mh']}  {r['split']}",fill='black');canvas.paste(Image.merge('RGB',(raw,raw,raw)),(0,y0+17));canvas.paste(rgb,(390,y0+17));canvas.paste(square,(780,y0+17))
 canvas.save(out/f'{task}_validation_panels.jpg',quality=90)
