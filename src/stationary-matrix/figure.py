"""Regenerate Fig. 13. Args: extracted GPU output, analysis directory, material-transfer code directory, output PDF."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
root,out,code,dest=map(Path,sys.argv[1:])
sys.path[:0]=[str(code.resolve()),str((code/'style').resolve())]
from paper_style import style,BLUE,RED,TEAL,GRAY
from experiment import case_path,D
from measure import causal_peak
style()
plt.rcParams.update({'axes.labelsize':8,'xtick.labelsize':7.1,'ytick.labelsize':7.1,'legend.fontsize':7.2})
fig,ax=plt.subplots(2,2,figsize=(5.48,4.65))
fig.subplots_adjust(left=.11,right=.983,top=.875,bottom=.105,hspace=.54,wspace=.43)
a,b,c,d=ax.flat
for cap,f,ls,color,label in [(.3,.25,'-',BLUE,'0.3, 1/4'),(.3,.5,'--',RED,'0.3, 1/2'),(1.5,.5,'-.',TEAL,'1.5, 1/2')]:
    with np.load(case_path(root/'results',192,4,cap,20,f,2)) as z:g=z['g'];dt=float(z['dt'])
    t=np.arange(len(g))*dt;l=np.arange(0.,3.51,.0125)
    a.plot(t,D*g,ls=ls,c=color,label=r'$(c,f)=('+label+')$',lw=1.35)
    a.plot(t[[g.argmin(),g.argmax()]],D*g[[g.argmin(),g.argmax()]],'o',ms=2.6,color=color)
    b.plot(l,[D*causal_peak(g,i/dt) for i in l],ls=ls,c=color,lw=1.35)
a.set(xlim=(0,3.5),xlabel=r'Time, $t/t_0$',ylabel=r'Step response, $dG$');a.axhline(0,c=GRAY,lw=.6,zorder=0)
b.set(xlim=(0,3.5),ylim=(0,.345),xlabel=r'Return interval, $\ell/t_0$',ylabel=r'Maximum excursion, $M(\ell)$')
b.axhline(.23,c='0.22',ls=':',lw=1)
fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.999),ncol=3,columnspacing=1.25,handlelength=2.4)
rows=[r for r in csv.DictReader((out/'curvature.csv').open()) if r['bounded']=='True']
c.scatter([float(r['relative_level']) for r in rows],[float(r['abs_error']) for r in rows],s=3.5,c=BLUE,alpha=.42,linewidths=0)
c.set(xscale='log',yscale='log',xlim=(.0015,1.05),ylim=(.003,100),xlabel=r'Level depth / weak-lobe fraction, $\epsilon/\eta$',ylabel='Width-ratio error (%)')
c.axvline(.1,color=GRAY,ls=':',lw=.9)
rows=list(csv.DictReader((out/'transfer_bias.csv').open()))
for K,col,mark in [(10,BLUE,'o'),(20,RED,'x')]:
    z=[r for r in rows if int(r['K'])==K];x=np.array([float(r['target']) for r in z]);y=np.array([float(r['prediction']) for r in z])
    d.plot(x,100*(y/x-1),ls='none',color=col,mfc='none',marker=mark,ms=3.2,mew=.75,label=f'$K={K}$')
d.axhline(0,color=GRAY,lw=.7);d.axvline(.23,color=GRAY,ls=':',lw=.9)
d.set(xlim=(.13,.36),ylim=(-1.22,.38),xlabel='Computed maximum excursion',ylabel='Signed peak error (%)')
d.legend(loc='upper center',ncol=2,handlelength=.8,columnspacing=1,frameon=False)
for ax,key in zip(ax.flat,'abcd'):ax.set_title('('+key+')',fontsize=8.7,loc='left',pad=3)
fig.savefig(dest,bbox_inches='tight',pad_inches=.1);plt.close(fig)
