import os
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullLocator
from matplotlib.lines import Line2D
import numpy as np
from pypdf import PdfReader,PdfWriter,Transformation
from pypdf._page import PageObject
ROOT=Path(__file__).resolve().parents[1]
rr=list(csv.DictReader((ROOT/'results/scores.csv').open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.linewidth':.65,'pdf.fonttype':42,'xtick.labelsize':8,'ytick.labelsize':8})
fig,axs=plt.subplots(1,2,figsize=(505.44/72,2.54),gridspec_kw={'width_ratios':[1.3,1.]})
fig.subplots_adjust(left=.085,right=.98,top=.87,bottom=.26,wspace=.38)
ax,bx=axs
teal='#177268';orange='#A44221'
for phase,mark in [('A','o'),('B','D')]:
 rows=[r for r in rr if r['panel']==phase];x=np.array([float(r['A']) for r in rows])
 ax.errorbar(x,[float(r['observed']) for r in rows],yerr=[float(r['tolerance']) for r in rows],fmt=mark,color='#20252c',ms=4.3,capsize=2.2,ecolor='#a2abb0',elinewidth=.85,mew=.75,zorder=2)
 for method,symbol,col in [('primary','x',orange),('secondary','+',teal)]:
  ax.plot(x,[float(r[method]) for r in rows],linestyle='none',marker=symbol,ms=6.4,mew=1.25,color=col,zorder=3)
 for prefix,obs,color in [('minus','tm','#194E80'),('plus','tp','#A44221')]:
  bx.plot([float(r[obs]) for r in rows],[float(r['secondary_'+prefix]) for r in rows],linestyle='none',marker=mark,ms=4.9,mew=.8,mfc='white' if phase=='B' else color,color=color)
ax.axhline(.084375,ls=':',lw=.85,color='#777777',zorder=1)
ax.set_xscale('log');ax.set_xticks([1,1.5,2,3,4,6,8]);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'));ax.xaxis.set_minor_locator(NullLocator())
ax.set(xlim=(.91,8.65),ylim=(.016,.113),xlabel='Width / height',ylabel='Peak-time gap / $t_0$')
ax.set_title('(e) Rotation gap',loc='left',fontweight='semibold')
bx.plot([.50,.70],[.50,.70],color='#80858b',lw=.8,ls='--')
lim=[.515,.685];bx.set(xlim=lim,ylim=lim,xticks=[.52,.56,.60,.64,.68],yticks=[.52,.56,.60,.64,.68],xlabel='Direct peak time / $t_0$',ylabel='Travel-clock prediction / $t_0$')
bx.set_title('(f) Individual peak times',loc='left',fontweight='semibold')
for ax0 in axs:
 ax0.spines[['top','right']].set_visible(False)
 ax0.tick_params(length=3,width=.65)
handles=[Line2D([],[],marker=m,ls='none',color=c,markersize=5,label=l) for m,c,l in [('o','#20252c','Initial widths'),('D','#20252c','Additional widths'),('x',orange,'Wall to core'),('+',teal,'Travel clock')]]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.43,.005),ncol=4,frameon=False,fontsize=7.6,columnspacing=1.35,handlelength=1)
bx.text(.97,.03,'Blue: −4   Orange: +4',transform=bx.transAxes,ha='right',fontsize=7.4)
out=Path(os.environ.get('ASPECT_FIGURES', ROOT/'figures'))
fig.savefig(out/'Peak_time_predictions.pdf')
fig.savefig(out/'Peak_time_predictions.png',dpi=200)
