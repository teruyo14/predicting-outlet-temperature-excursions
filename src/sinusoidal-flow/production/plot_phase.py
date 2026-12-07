"""Generate the four panels using only archived simulation and forecast output."""
import os,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import csv
root=Path(__file__).resolve().parents[1];out=root/'results'
def load(tag,source):
    with np.load(out/source/(tag+'.npz')) as z:return {k:z[k] for k in z.files}
def records(src):return list(csv.DictReader(src.open()))
blue='#146c93';orange='#bb5525';grey='#505761';lav='#845298'
plt.rcParams.update({'font.size':8.6,'axes.labelsize':9.2,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'font.family':'DejaVu Sans','legend.frameon':False})
fig,axs=plt.subplots(2,2,figsize=(7.0,4.75),layout='constrained')
ax=axs[0,0];pairs=records(out/'scores/first_arrival/step_rotation_pairs.csv')
for a,mark in [(2,'o'),(3,'^')]:
 v=[x for x in pairs if int(x['aspect'])==a];ax.scatter([float(x['direct']) for x in v],[float(x['pred']) for x in v],facecolors='none',edgecolors=blue if a==2 else orange,marker=mark,s=26,lw=.9,label=f'W/H = {a}')
ax.plot([0,.61],[0,.61],':',c=grey,zorder=0);ax.set(xlim=(-.012,.61),ylim=(-.012,.61),xlabel='Direct rotation delay / $t_0$',ylabel='Predicted delay / $t_0$');ax.legend(fontsize=7,loc='upper left')
t=np.arange(193)/64
tag='A3_P2_R+4';ax=axs[0,1]
for name,source,sty,co in [('3-D, h = 20','reference/medium','-',grey),('32 modes','prediction','--',blue)]:
 y=load(tag,source)['steps'][0];ax.plot(t,y,sty,c=co,label=name);i=np.nonzero((y[1:-1]<y[:-2])&(y[1:-1]<y[2:]))[0][0]+1;ax.plot(t[i],y[i],'o',mfc=co,mec=co,ms=4)
ax.set(xlim=(.46,1.12),ylim=(-.103,-.086),xlabel='Age after step / $t_0$',ylabel='Step response');ax.legend(fontsize=7,loc='upper right')
ax=axs[1,0];v=[x for x in records(out/'scores/medium/errors.csv') if x['flow']=='A3_P2_R-4' and int(x['phase'])==12]
for m,ycol,c,sty,l in [('phase','peak',grey,'-','3-D'),('phase','peak_pred',blue,'--','Phase-specific'),('shift','peak_pred',orange,'-.','Translated'),('discharge','peak_pred',lav,':','Flow-rate scaled')]:
 w=[x for x in v if x['model']==m];xx=[float(x['lag']) for x in w];yy=[float(x[ycol]) for x in w];ax.plot(xx,yy,sty,c=c,lw=1.5,label=l);k=np.argmax(yy);ax.plot(xx[k],yy[k],'o',mfc='none',mec=c,ms=5)
ax.set(xlabel='Reversal interval / $t_0$',ylabel='Maximum absolute excursion');ax.legend(fontsize=7,ncol=2,loc='upper left')
ax=axs[1,1];tag='A3_P1_R+4'
for name,source,sty,c in [('3-D, h = 20','reference/medium','-',grey),('32 modes','prediction','--',blue)]:
 y=load(tag,source)['steps'];w=y[0].copy();w[16:]-=y[4,:-16];ax.plot(t,w,sty,c=c,lw=1.5,label=name);k=np.argmax(abs(w));ax.plot(t[k],w[k],'o',mec=c,mfc=c,ms=4)
ax.axhline(0,color='#999999',lw=.5);ax.set(xlim=(0,1.6),xlabel='Age after switch-on / $t_0$',ylabel='Returned temperature signal');ax.legend(fontsize=7,loc='lower right')
for ax,tag in zip(axs.flat,['(a)  First minimum, paired rotations','(b)  Shallow first minimum','(c)  Competing reversal intervals','(d)  Competing peak times']):
 ax.set_title(tag,loc='left',fontsize=9.4,fontweight='bold');ax.tick_params(length=3)
fig.savefig(out/'unsteady-phase.pdf');fig.savefig(root.parent/'build/unsteady-phase.png',dpi=145)
