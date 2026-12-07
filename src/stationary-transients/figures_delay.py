"""Figures 3 and 6. All panels use computed field data or identified analytic predictions."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from paper_style import save,panel,BLUE,RED,TEAL,GRAY,INK
from field_plates import cut,cm
ROOT=Path(__file__).parent;OUT=ROOT/'results/delay'
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def ports(book):
    fig=plt.figure(figsize=(8.35,5.9))
    grid=fig.add_gridspec(2,2,left=.09,right=.98,bottom=.11,top=.965,hspace=.95,wspace=.37,height_ratios=[.85,1.16])
    with np.load(OUT/'physical_direct.npz') as f:
        t=f['time'];h=f['y'][:,0];marks=f['field_indices']
        volumes=[f[f'field_{idx}'] for idx in marks]
        see=max(np.max(abs(v)) for v in volumes)
        from matplotlib.colors import AsinhNorm
        norm=AsinhNorm(linear_width=.12,vmin=-see,vmax=see)
        for j,volume in enumerate(volumes):
            a=fig.add_subplot(grid[0,j]);cut(a,volume,norm)
            panel(a,'ab'[j],f'Outlet {"minimum" if j==0 else "maximum"},  t / $t_0$ = {t[marks[j]]:.3f}')
            face=volume[-1,:,2:];weight=f['weights']
            face_ax=fig.add_axes([.149+.518*j,.563,.18,.080])
            face_ax.imshow(face.T,origin='lower',extent=[0,3,0,1],aspect='auto',cmap=cm,norm=norm,interpolation='nearest')
            face_ax.set(xticks=[],yticks=[])
            face_ax.set_title(f'Outlet: positive T carries {100*weight[face>0].sum():.1f}% of flow',fontsize=7.1,pad=3)
        bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.384,.585,.24,.015]),
                         orientation='horizontal',ticks=[-see,-.2,0,.2,see])
        bar.set_ticks([-see,-.2,0,.2,see],labels=[f'−{see:.2f}','−0.2','0','0.2',f'{see:.2f}']);bar.ax.tick_params(labelsize=6.8,pad=1,length=2)
        bar.set_label(r'Local temperature deviation / $\Delta T_0$',size=7.6,labelpad=1)
        a=fig.add_subplot(grid[1,0])
        with np.load(OUT/'ports_R4_c0.6.npz') as p:
            one=p['g'];pos=np.arange(len(one))*float(p['clock'])
            a.plot(pos,one[:,0]/np.sqrt(2),'--',lw=1.1,color=RED,label='Upstream')
            a.plot(pos,-one[:,1]/np.sqrt(2),':',lw=1.5,color=BLUE,label='Downstream')
        a.plot(t,h,color=INK,label='Both heaters');a.plot(t[marks],h[marks],'o',mfc='white',mec=INK,ms=4)
        a.axhline(0,color=GRAY,lw=.55)
        a.set(xlim=(0,2.5),ylim=(-.19,.15),xlabel='Time after simultaneous switch / $t_0$',ylabel='Outlet temperature deviation')
        a.legend(loc='lower right',fontsize=7);panel(a,'c','Heat arriving from the two axial halves')
        b=fig.add_subplot(grid[1,1]);d=2*np.sin(.55)
        for r,co in [(0,BLUE),(4,RED)]:
            with np.load(OUT/f'ports_R{r}_c0.6.npz') as q:
                v=(q['g'][:,0]-q['g'][:,1])/np.sqrt(2);dt=float(q['clock'])
                steps=np.arange(1,round(1.65/dt)+1)
                vals=[d*np.max(abs(v[s:]-v[:-s])) for s in steps]
                b.plot(steps*dt,vals,color=co,label=f'R = {r}')
        b.plot(f['lags'],f['peaks'][1:],'o',mfc='white',mec=INK,ms=4.7,label='Direct, R = 4')
        b.set(xlim=(0,1.65),ylim=(0,.285),xlabel='Interval between return commands / $t_0$',ylabel='Maximum outlet excursion')
        b.legend(loc='lower right',fontsize=7);panel(b,'d','No programmed heater delay')
    save(fig,book,'Core_Figure_03.png')

def actuator(book, filename='Core_Figure_06.png'):
    fig,axes=plt.subplots(2,2,figsize=(8.35,5.7))
    fig.subplots_adjust(left=.10,right=.98,top=.94,bottom=.11,wspace=.40,hspace=.61)
    a,b,c,e=axes.flat
    rows=read('bands_vs_smoothing.csv')
    # The upper and lower components meet where the central interval closes.
    for kind,col in [('box',BLUE),('exponential',RED)]:
        sel=[r for r in rows if r['wave']=='L4_R4' and r['kernel']==kind]
        present=[r for r in sel if int(r['n'])>0]
        spread=np.array([float(r['sd']) for r in present])
        edges=[list(map(float,r['edges'].split())) for r in present]
        split=[i for i,endpoints in enumerate(edges) if len(endpoints)==4]
        mid=np.mean(edges[split[0]][1:3])
        endpoints=np.array([v if len(v)==4 else [v[0],mid,mid,v[-1]] for v in edges])
        for j in (0,2):
            if kind=='box':a.fill_betweenx(spread,endpoints[:,j],endpoints[:,j+1],color=BLUE,alpha=.19,lw=0)
        for j in (0,3):a.plot(endpoints[:,j],spread,color=col,lw=1.15,ls='-' if kind=='box' else '--')
        for j in (1,2):
            idx=[split[0]-1,*split]
            a.plot(endpoints[idx,j],spread[idx],color=col,lw=1.15,ls='-' if kind=='box' else '--')
    a.plot([],[],color=BLUE,label='Linear rise');a.plot([],[],'--',color=RED,label='First order')
    a.set(xlabel='Return interval / $t_0$',ylabel='Actuator lag spread  σ / $t_0$',xlim=(3.71,4.64),ylim=(0,.147))
    a.legend(fontsize=7,loc='upper center',ncol=2);panel(a,'a','Intervals exceeding the fixed limit')
    curves=read('return_envelope.csv')
    for sd,col,ls in [(0.,GRAY,'--'),(.11,BLUE,'-'),(.14,RED,':')]:
        s=[r for r in curves if r['wave']=='upwind_64x32x16_R4_c0.6' and r['kernel']=='box' and float(r['sd'])==sd]
        b.plot([float(r['lag']) for r in s],[float(r['M']) for r in s],ls,color=col,label=f'σ = {sd:g}')
    for i in range(5):
        with np.load(OUT/f'direct_{i}.npz') as f:
            b.plot(float(f['lag']),float(f['peak']),'o',ms=4,mfc='white',mec=INK,label='Direct' if i==0 else None)
    b.axhline(.6259196744110879,color=INK,lw=.7)
    b.set(xlim=(3.68,4.69),ylim=(.565,.666),xlabel='Return interval / $t_0$',ylabel='Maximum outlet excursion')
    b.legend(fontsize=6.8,ncol=2,loc='lower center');panel(b,'b','Directly driven heated duct')
    local=read('variance_law.csv');q=np.linspace(0,1.1,400)
    c.plot(q,np.sqrt(np.maximum(1-q*q,0)),color=INK,lw=1.2,label='Local prediction')
    for kind,col,m in [('box',BLUE,'o'),('exponential',RED,'+')]:
        sub=[r for r in local if r['kernel']==kind and float(r['eps'])==.0001]
        for x in sorted(set(float(r['q']) for r in sub)):
            ys=[float(r['width_ratio']) for r in sub if float(r['q'])==x]
            c.plot(np.full(len(ys),x),ys,m,ms=4.2,mec=col,mfc='white',label=('Linear rise' if kind=='box' else 'First order') if x==0 else None)
    c.set(xlim=(-.03,1.14),ylim=(-.05,1.10),xlabel='Actuator lag spread / critical spread',ylabel='Band half-width / step half-width')
    c.legend(fontsize=7,loc='lower left');panel(c,'c','Narrowing near two smooth peaks')
    survey=read('schedule_survey.csv');ds=sorted(set(float(r['delay']) for r in survey))
    fractions=[];cert=[]
    for v in ds:
        group=[r for r in survey if float(r['delay'])==v];total=sum(int(r['cases']) for r in group)
        fractions.append(sum(int(r['naive_wrong']) for r in group)/total)
        cert.append(sum(int(r['cases'])*int(r['certified']) for r in group)/total)
    e.plot(ds,100*np.array(fractions),'o-',color=RED,ms=4,label='Peak-only errors')
    e.plot(ds,100*np.array(cert),'s--',color=BLUE,ms=4,mfc='white',label='Certified decisions')
    e.set(xlim=(.10,4.12),ylim=(-3,105),xticks=[.25,1,2,4],xlabel='Minimum programmed delay / $t_0$',ylabel='Fraction of designs (%)')
    e.legend(fontsize=7,loc='upper left');panel(e,'d','When isolated pulses predict exceedance')
    save(fig,book,filename)
