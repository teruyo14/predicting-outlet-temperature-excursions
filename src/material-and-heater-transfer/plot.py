"""Generate the four panels for Appendix E from the heater-transfer records."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from measure import causal_peak
from experiment import DT,D,case_path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'style'))
from paper_style import BLUE,RED,GRAY,style
style()
cases=list(csv.DictReader((root/'cases.csv').open()))
w=[r for r in csv.DictReader((root/'widths.csv').open()) if r['nx']=='96' and float(r['margin'])==.001]
hold=[r for r in csv.DictReader((root/'predictions.csv').open()) if r['method']=='log_interpolation']
fig,axs=plt.subplots(2,2,figsize=(7.1,4.65),layout='constrained')
a,b,c,e=axs.ravel()
for f,col,ls in [(.25,BLUE,'-'),(.5,RED,'--')]:
    with np.load(case_path(root/'results',96,0,.9,40,f,2)) as z:g=z['g']
    t=np.arange(len(g))*DT
    a.plot(t,D*g,color=col,ls=ls,label=f'$f={f:g}$')
    a.scatter([g.argmin()*DT,g.argmax()*DT],D*np.array([g.min(),g.max()]),s=15,c=col,zorder=4)
    l=np.arange(0,3.01,.0125)
    y=np.array([causal_peak(g,v/DT)/np.ptp(g) for v in l])
    b.plot(l,y,color=col,ls=ls)
a.axhline(0,color='.75',lw=.6,zorder=0);a.set(xlim=(0,3),xlabel=r'Time, $t/t_0$',ylabel=r'Step response, $dG$');a.legend(loc='lower right')
b.axhline(.92,color=GRAY,ls=':',lw=1);b.set(xlim=(0,3),ylim=(.7,1.015),xlabel=r'Return interval, $\ell/t_0$',ylabel=r'Peak / largest peak')
for r in w:
    c.plot(float(r['prediction']),float(r['ratio']),'o',mec=BLUE,mfc='white',ms=3.3,alpha=.76)
c.plot([1.9,14.5],[1.9,14.5],color=GRAY,ls='--',lw=.9,zorder=0)
c.set(xscale='log',yscale='log',xlim=(1.9,14.5),ylim=(1.9,14.5),xlabel='Curvature prediction',ylabel='Measured width / duration')
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
for axis in [c.xaxis,c.yaxis]:
    axis.set_major_locator(FixedLocator([2,4,8,12]));axis.set_major_formatter(FixedFormatter(['2','4','8','12']));axis.set_minor_locator(NullLocator())
for r in hold:
    fail=r['peak_class_correct']=='False';e.plot(float(r['peak']),float(r['pred_peak']),'x' if fail else 'o',color=RED if fail else BLUE,ms=6 if fail else 3.1,mfc='none',zorder=7 if fail else 3)
e.plot([.17,.36],[.17,.36],color=GRAY,ls='--',lw=.85);e.axhline(.23,color=GRAY,ls=':',lw=.8);e.axvline(.23,color=GRAY,ls=':',lw=.8)
e.set(xlim=(.175,.355),ylim=(.175,.355),xlabel='Computed peak at withheld conductivity',ylabel='Interpolated peak')
for ax,name in zip(axs.ravel(),'abcd'):
    ax.set_title('('+name+')',loc='left',pad=3,fontsize=9.5)
fig.savefig(sys.argv[1],bbox_inches='tight',pad_inches=.04)
