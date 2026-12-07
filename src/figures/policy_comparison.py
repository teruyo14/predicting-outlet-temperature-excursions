"""Figure S13. Panel data are supplied next to this script."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from paths import save, BLUE, INK, TEAL, VERMILION
DATA=Path(__file__).resolve().parent
GRAY = '#70747c'
def read(name):
    with (DATA/name).open() as stream:
        return list(csv.DictReader(stream))
def panel(ax,letter,title):
    ax.set_title(f'({letter})  {title}',loc='left',fontsize=9,fontweight='semibold',pad=8)
plt.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(8.8,6.2))
a,b,c,d=axes.flat
fig.subplots_adjust(left=.10,right=.97,top=.93,bottom=.10,wspace=.52,hspace=.83)
rows=read('timing.csv')
for rot,col,ls in [(-4,BLUE,'-'),(-2.5,BLUE,'--'),(2.5,VERMILION,'--'),(4,VERMILION,'-')]:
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
groups=['matched','unseen','all']
labels=['|R| = 2.5','|R| = 4','All four']
costs=read('selected_costs.csv')
for method,offset,color,marker in [('trust',-.15,BLUE,'o'),('ppo',0,VERMILION,'s'),('grpo',.15,TEAL,'^')]:
    values=[float(next(r for r in costs if (r['flux'],r['group'],r['method'])==('DC',g,method))['cost']) for g in groups]
    c.scatter([i+offset for i in range(3)],values,s=23,color=color,marker=marker,label='TherMoFA' if method=='trust' else method.upper())
c.set(xticks=range(3),xticklabels=labels,xlim=(-.45,2.45),ylim=(.148,.224),ylabel='Mean test cost, J')
c.legend(ncol=3,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.20),columnspacing=.8,handletextpad=.25)
panel(c,'c','Cost at validation-selected settings')
rows=read('selected_contrasts.csv')
for method,col,marker,offset in [('ppo',VERMILION,'s',-.11),('grpo',TEAL,'^',.11)]:
    for i,group in enumerate(groups):
        row=next(r for r in rows if (r['flux'],r['against'],r['group'])==('DC',method,group))
        val,lo,hi=[1000*float(row[k]) for k in ('difference','low','high')]
        d.errorbar(val,i+offset,xerr=[[val-lo],[hi-val]],fmt=marker,color=col,ms=4,mfc='white',capsize=2,lw=1.1,label=method.upper() if i==0 else None)
d.axvline(0,color=INK,lw=.8)
d.set(yticks=range(3),yticklabels=labels,ylim=(2.4,-.45),xlabel=r'$10^3 (J_{\mathrm{TherMoFA}}-J_{\mathrm{other}})$')
d.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.29),fontsize=7)
panel(d,'d','Paired differences in test cost')
save(fig,'Supplement_Figure_S13.pdf',pad_inches=.23)
