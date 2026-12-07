"""Returned fine-grid transfer and the frozen two-coefficient controllers."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from paper_style import BLUE,RED,TEAL,GRAY,INK,save,panel
DATA=Path(__file__).resolve().parent/'results'
def read(name):
    with (DATA/name).open() as f:return list(csv.DictReader(f))
def gpu_figure(book):
    fig,axes=plt.subplots(2,2,figsize=(8.45,5.9));a,b,c,d=axes.flat
    fig.subplots_adjust(left=.105,right=.98,top=.95,bottom=.095,wspace=.48,hspace=.67)
    rows=read('timing.csv')
    for rot,col,ls in [(-4,BLUE,'-'),(-2.5,BLUE,'--'),(2.5,RED,'--'),(4,RED,'-')]:
        z=[v for v in rows if v['grid']=='160x112x56' and float(v['R'])==rot and v['min_lead']!='']
        a.plot([float(v['gap']) for v in z],[float(v['min_lead']) for v in z],ls,color=col,label=f'${rot:+g}$',lw=1.35)
    a.set(xlabel='Return interval / $t_0$',ylabel='Minimum advance / $t_0$',ylim=(-.015,.408))
    a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.26),fontsize=7,handlelength=1.3,columnspacing=.8)
    panel(a,'a','How early the upstream pulse must start')
    rows=read('long_envelope.csv');limit=.6259196744110879
    for grid,color,ls,lab in [('144x96x48',GRAY,'--','144 × 96 × 48'),('160x112x56',BLUE,'-','160 × 112 × 56')]:
        v=[r for r in rows if r['grid']==grid]
        b.plot([float(r['gap']) for r in v],[(float(r['M'])-limit)*1000 for r in v],ls,color=color,label=lab)
    b.axhline(0,color=INK,lw=.75);b.set(xlabel='Return interval / $t_0$',ylabel=r'Peak minus limit  ($\times 10^{-3}$)',xlim=(12.285,12.415))
    b.legend(fontsize=7,loc='lower center');panel(b,'b','Long return near the temperature limit')
    rows=read('risk_budget.csv')
    for m,color,marker in [('trust',BLUE,'o'),('ppo',RED,'s'),('grpo',TEAL,'^')]:
        v=[r for r in rows if r['method']==m];n=sorted({int(r['trajectories']) for r in v})
        c.plot(np.array(n)/1024,[np.mean([float(r['cost']) for r in v if int(r['trajectories'])==k]) for k in n],
               '-'+marker,ms=3.6,lw=1.2,color=color,mfc='white',label='TherMoFA' if m=='trust' else m.upper())
    c.set(xlabel='Training episodes / 1024',xticks=range(7),ylabel='Mean exceedance-weighted cost')
    c.legend(fontsize=7,loc='upper right');panel(c,'c','Policy transfer at fixed training budgets')
    rows=read('risk_summary.csv')
    for m,col,marker,offset in [('ppo',RED,'s',-.09),('grpo',TEAL,'^',.09)]:
        for i,g in enumerate(['negative','positive','all']):
            r=next(v for v in rows if v['method']==m and v['grid']=='160x112x56' and v['group']==g)
            val,lo,hi=[1000*float(r[k]) for k in ('diff','lo','hi')]
            d.errorbar(val,i+offset,xerr=[[val-lo],[hi-val]],fmt=marker,color=col,ms=4,mfc='white',capsize=2,lw=1.1,label=m.upper() if i==0 else None)
    d.axvline(0,color=INK,lw=.8);d.set(yticks=range(3),yticklabels=['Negative','Positive','All four'],xlabel=r'$10^3\,(J_{\mathrm{TherMoFA}}-J_{\mathrm{other}})$',ylim=(-.45,2.58))
    d.legend(loc='upper left',ncol=2,fontsize=7,handlelength=1.2)
    panel(d,'d','Paired differences by direction of rotation')
    save(fig,book,'Core_Figure_07.png')
