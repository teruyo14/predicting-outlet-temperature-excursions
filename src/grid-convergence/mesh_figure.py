from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'results';d=json.loads((out/'mesh.json').read_text())
rows=[r for r in d['grids'] if r['clock']==24];blue='#194E80';red='#A44221'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(7.9,3.4))
n=np.array([r['h'] for r in rows]);P=np.array([r['P'] for r in rows])
x=1000/n**2;a.plot(x,P,'o-',color=blue,lw=1);a.axhline(.23,color='.35',ls='--',lw=.9)
for g in d['triples']['P']:
 i=next(j for j,r in enumerate(rows) if r['h']==g['h'])
 a.errorbar(x[i],P[i],g['U'],fmt='o',mfc='white',mec=blue,ecolor=blue,capsize=3,ms=4)
a.plot(0,d['triples']['P'][-1]['extrapolated'],marker='D',color=red,ms=4)
a.set(xlabel=r'Squared cell size, $10^3/N^2$',ylabel='Maximum reversal excursion, P')
a.ticklabel_format(axis='y',style='plain',useOffset=False)
a.set_title('(a)  Peak and grid uncertainty',loc='left',fontweight='bold',fontsize=10)
for key,c,m,label in [('width227',blue,'o','Fixed level 0.227'),('width999',red,'s','99.9% of each grid peak')]:
 b.plot(n,[r[key] for r in rows],marker=m,ls='-' if m=='o' else '--',color=c,label=label,lw=1.2,ms=4)
b.set(xlabel='Thermal cells per height, N',ylabel='Width of violating return intervals / $t_0$');b.set_xticks(n);b.legend(frameon=False,fontsize=7.5,loc='upper right')
b.set_title('(b)  Width near the peak',loc='left',fontweight='bold',fontsize=10)
fig.subplots_adjust(left=.102,right=.984,bottom=.19,top=.88,wspace=.39)
for ext in ['png','pdf']:fig.savefig(out/('Grid_convergence.'+ext),dpi=210,bbox_inches='tight')

