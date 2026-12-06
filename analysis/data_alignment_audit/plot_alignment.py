import csv
from pathlib import Path
import matplotlib.pyplot as plt
OUT=Path(__file__).parent
rows=list(csv.DictReader((OUT/'texture_alignment_curves.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
for i,task in enumerate(('apo','fasc')):
 for j,axis in enumerate(('horizontal','vertical')):
  sub=[r for r in rows if r['task']==task and r['axis']==axis];x=[int(r['shift']) for r in sub]
  for key,label in [('image_mean','Image mean'),('group_mean','Equal group mean')]:
   axes[i,j].plot(x,[float(r[key]) for r in sub],marker='.',label=label)
  axes[i,j].axvline(0,color='black',alpha=.3);axes[i,j].set_title(f'{task.upper()} – {axis}');axes[i,j].set_ylabel('Mean local brightness residual');axes[i,j].set_xlabel('Mask shift on 512-pixel grid')
  axes[i,j].legend(fontsize=8);axes[i,j].grid(alpha=.2)
fig.suptitle('Exploratory label / local texture alignment');fig.tight_layout();fig.savefig(OUT/'texture_alignment_curves.png',dpi=150);plt.close(fig)
