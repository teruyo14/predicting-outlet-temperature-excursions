"""Matched control experiments: directly integrated fields and intervention curves."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.cm import ScalarMappable
from paper_style import BLUE,RED,TEAL,GRAY,INK,panel,save
from field_plates import cut,cm

RESULTS=Path(__file__).resolve().parents[1]/'correction'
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

