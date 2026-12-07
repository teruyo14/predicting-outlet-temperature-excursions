"""Matched control experiments: directly integrated fields and intervention curves."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.cm import ScalarMappable
from paper_style import BLUE,RED,TEAL,GRAY,INK,panel,save
from field_plates import cut,cm

RESULTS=Path(__file__).resolve().parent/'results'
def read(name):
    with (RESULTS/name).open() as stream:
        return list(csv.DictReader(stream))

def focus(book):
    with np.load(RESULTS/'direct_volume.npz') as f:
        time,y,field,mark=(f[k] for k in ('time','measured','field_at_peak','mark'))
    fig=plt.figure(figsize=(8.45,5.65))
    axes=[fig.add_axes(rect) for rect in ([.045,.598,.443,.31],[.53,.598,.443,.31],[.087,.109,.37,.315],[.589,.109,.375,.315])]
    delta=field[:,:,:,1:]-field[:,:,:,0,None]
    vmax=np.ceil(np.max(abs(delta))*10)/10
    norm=AsinhNorm(linear_width=vmax/20,vmin=-vmax,vmax=vmax)
    for j,title in enumerate(['Upstream correction','Downstream correction']):
        cut(axes[j],delta[:,:,:,j],norm)
        panel(axes[j],chr(97+j),title)
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.26,.574,.49,.021]),orientation='horizontal')
    ticks=np.array([-1,-.2,0,.2,1])*vmax
    cb.set_ticks(ticks,labels=[f'{v:.2g}' for v in ticks]);cb.set_label('Local temperature change due to correction',fontsize=8,labelpad=1)
    cb.ax.minorticks_off()
    a,b=axes[2:]
    a.axvspan(.675,1.075,color='#eeeeee',zorder=0)
    for j,(name,col,ls) in enumerate([('Uncorrected',INK,'-'),('Upstream',RED,'--'),('Downstream',BLUE,'-.')]):
        a.plot(time,y[:,j],ls,color=col,label=name,lw=1.3)
    a.axhline(.23,ls=':',color=GRAY,lw=1);a.axvline(time[mark],ls=':',color=GRAY,lw=.8)
    a.set(xlim=(0,2.75),xlabel='Time / transit time',ylabel='Outlet temperature deviation')
    a.legend(fontsize=7,loc='upper right')
    rows=[r for r in read('timing.csv') if r['group']=='initial' and float(r['R'])==4 and float(r['c'])==.6]
    for method,col,ls in [('off',INK,'-'),('up',RED,'--'),('down',BLUE,'-.')]:
        sub=[r for r in rows if r['method']==('up' if method=='off' else method)]
        b.plot([float(r['gap']) for r in sub],[float(r['off' if method=='off' else 'best']) for r in sub],ls,color=col,lw=1.5)
    b.axhline(.23,ls=':',color=GRAY,lw=1);b.set(xlim=(.05,2),xlabel='Return interval / transit time',ylabel='Largest absolute deviation')
    panel(a,'c','Direct outlet traces');panel(b,'d','Best attainable peak at each interval')
    save(fig,book,'Core_Figure_04.png')

def summary(book):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.45,3.6))
    fig.subplots_adjust(left=.115,right=.965,top=.90,bottom=.19,wspace=.60)
    timing=read('timing.csv')
    methods=['up','up_scaled','up_early','up_early_scaled','down']
    for group,col,marker,offset,label in [('initial',BLUE,'o',-.1,'Original six'),('fresh',RED,'s',.1,'New eight')]:
        yy=np.arange(len(methods))
        for j,m in enumerate(methods):
            sub=[r for r in timing if r['group']==group and r['method']==m and float(r['off'])>.23+1e-10]
            a.plot(100*np.mean([float(r['best'])<=.23+1e-10 for r in sub]),j+offset,marker,color=col,mfc='white' if group=='fresh' else col,label=label if j==0 else None,ms=5)
        fixed=read(group+'_fixed.csv')
        for_plot={}
        for r in fixed:
            if int(r['open_cross']):
                for_plot.setdefault(-float(r['amplitude']),[]).append(1-int(r['cross']))
        xs=sorted(for_plot);b.plot(xs,[100*np.mean(for_plot[x]) for x in xs],color=col,lw=1.15,label=label)
        trial=read(group+'_intervention.csv')
        for m,mk in [('two_gain','o'),('templates','^')]:
            sub=[r for r in trial if r['method']==m];v=[r for r in sub if int(r['open_cross'])]
            b.scatter(np.mean([float(r['abs_a']) for r in sub]),100*(1-sum(int(r['cross']) for r in v)/sum(int(r['n']) for r in v)),marker=mk,facecolors='white',edgecolors=col,s=45,zorder=5)
    a.set(yticks=yy,yticklabels=['Upstream','Peak matched','Advanced','Both changes','Downstream'],xlabel='Rescued intervals (%)',xlim=(-5,106));a.invert_yaxis();a.grid(axis='x',alpha=.15);a.legend(fontsize=7,loc='center right',bbox_to_anchor=(1.03,.65))
    b.set(xlabel='Mean absolute correction',ylabel='Rescued intervals (%)',xlim=(-.008,.365),ylim=(-4,106))
    b.plot([],[],'o',mfc='white',mec=INK,ms=5,label='Two gains');b.plot([],[],'^',mfc='white',mec=INK,ms=5,label='Templates')
    b.legend(fontsize=6.7,loc='lower right',ncol=1)
    panel(a,'a','Timing and strength');panel(b,'b','Fixed and sensor-based corrections')
    save(fig,book,'Core_Figure_06.png')
