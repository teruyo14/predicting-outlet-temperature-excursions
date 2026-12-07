"""Regenerate Figure 11 from the accompanying tables of direct and predicted responses."""
from paths import save, BLUE, INK, VERMILION
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


root=Path(__file__).resolve().parent
d=np.genfromtxt(root/'material_phase_interaction.csv',delimiter=',',names=True)
y=np.genfromtxt(root/'material_phase_pulse.csv',delimiter=',',names=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(7.15,5.7),layout='constrained')
a,ret,ex,b=axes.flat
colors=[BLUE,VERMILION]
a.axhline(0,color='0.66',lw=.7)
for c,col,marker in zip([.4,1.2],colors,['o','s']):
    s=d[d['capacity']==c]
    a.plot(s['phase']/16,100*s['predicted'],lw=1.45,color=col,ls='-' if marker=='o' else '--')
    a.scatter(s['phase']/16,100*s['interaction'],s=15,marker=marker,
              facecolor='white',edgecolor=col,linewidth=.95,zorder=3,label=f'$c={c}$')
a.set(xlim=(-.025,.97),xticks=[0,.25,.5,.75,15/16],xticklabels=['0','1/4','1/2','3/4','15/16'],
      xlabel='Starting phase (cycles)',ylabel='Interaction, $100 I$ (%)')
a.legend(frameon=False,ncol=2,loc='upper left',handletextpad=.2,columnspacing=.7,fontsize=8)
b.axhline(0,color='0.72',lw=.7)
for name,col,ls,mark,lab in [('direct',INK,'-','o','Direct'),('projection',VERMILION,'--','s','32 modes')]:
    b.plot(y['t'],y[name],color=col,ls=ls,lw=1.55,label=lab)
    j=np.argmax(abs(y[name]));b.plot(y['t'][j],y[name][j],marker=mark,color=col,ms=5,mfc='white')
b.set(xlim=(-.06,3.3),xticks=[0,1,2,3],xlabel='Time after first switch, $t/t_0$',ylabel='Bulk-outlet excursion, $Y$')
b.legend(frameon=False,loc='upper left',fontsize=8)
r=np.genfromtxt(root/'material_phase_retention.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
for i,(cap,rc) in enumerate([(c,k) for c in [.4,1.2] for k in [.25,.5]]):
    subset=r[(r['capacity']==cap)&(r['resistance']==rc)]
    for j,(key,col,lab) in enumerate([('pulsatile_retained_fraction',colors[0],'Pulsatile'),('steady_retained_fraction',colors[1],'Steady')]):
        v=100*subset[key];x=i+(-.1 if j==0 else .1)
        ret.vlines(x,v.min(),v.max(),colors=col,lw=2)
        ret.hlines([v.min(), v.max()], x-.04, x+.04, color=col, lw=1)
        ret.scatter(x,v.mean(),s=22,color=col,marker=['o','s'][j],label=lab if i==0 else None)
ret.set(xlim=(-.45,3.45),xticks=range(4),xticklabels=['0.4, 0.25','0.4, 0.50','1.2, 0.25','1.2, 0.50'],
        ylim=(25,102),xlabel='Wall capacity ratio, interface resistance',ylabel='Retained excursion (%)')
ret.legend(frameon=False,ncol=2,loc='upper right',fontsize=8,handletextpad=.2,columnspacing=.6)
post=np.genfromtxt(root/'material_phase_exception.csv',delimiter=',',names=True)
ex.axhline(0,color='0.75',lw=.7)
ex.axvline(1.25,color='0.65',lw=.8,ls=':')
for name,col,ls,lab,mark in [('rc0',colors[0],'-','$r_c=0$','o'),('rc025',colors[1],'--','$r_c=0.25$','s')]:
    ex.plot(post['t'],post[name],color=col,ls=ls,lw=1.55,label=lab)
    j=abs(post[name]).argmax()
    ex.plot(post['t'][j],post[name][j],marker=mark,color=col,mfc='white',ms=5)
ex.set(xlim=(-.06,3.3),xticks=[0,1,2,3],xlabel='Time after first switch, $t/t_0$',ylabel='Bulk-outlet excursion, $Y$')
ex.legend(frameon=False,ncol=2,loc='lower right',fontsize=8,handlelength=1.5,columnspacing=.7)
for ax,label in zip(axes.flat,['(a) Phase dependence','(b) Attenuation at fixed interval','(c) Resistance-induced peak change','(d) Timing of the largest peak']):
    ax.set_title(label,loc='left',fontsize=10,pad=6,fontweight='semibold')
    ax.tick_params(direction='out',length=3)
save(fig, 'Figure_11.pdf')
