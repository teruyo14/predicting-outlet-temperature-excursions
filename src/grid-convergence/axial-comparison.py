"""Draw the held-out amplitude errors and two follow-up threshold cases."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1];r=root/'inputs'/'figure15'
with (r/'scores.csv').open() as f: rows=list(csv.DictReader(f))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(7.7,3.25),gridspec_kw={'width_ratios':[1.25,1]})
blue='#11658a';red='#a64720'
a,b=ax
for i,x in enumerate(rows):
    v=1000*float(x['off_error']);w=1000*float(x['on_error']);a.plot([i,i],[w,v],c='#999999',lw=1)
    a.scatter(i,v,color=red,s=25,marker='^');a.scatter(i,w,color=blue,s=23)
a.axhline(0,color='0.4',lw=.7);a.set_xticks([1.5,5.5,9.5,13.5],['2.5, 10','2.5, 40','3.5, 10','3.5, 40'])
for i in [3.5,7.5,11.5]:a.axvline(i,color='.87',lw=.7,zorder=-2)
a.set(xlabel='Width ratio, conductivity ratio',ylabel='Model minus 3D peak (×10³)',ylim=(-.4,14.5))
a.set_title('(a)  Sixteen held-out cases',loc='left',fontweight='bold',fontsize=10)
a.legend(handles=[Line2D([],[],color=red,ls='',marker='^',label='Axial wall conduction off'),Line2D([],[],color=blue,ls='',marker='o',label='Axial wall conduction on')],fontsize=7.4,frameon=False,loc='upper left')
old=json.loads((r/'retrospective.json').read_text())['old'];new=json.loads((r/'posthoc/case.json').read_text());closest=next(x for x in rows if x['on_decision']=='False')
for i,(vals,col,m) in enumerate([([old[0]['on'],float(closest['on'])],blue,'o'),([old[-1]['on'],new['on']],'#573768','s'),([old[0]['reference'],new['fine']],'black','x')]):
    b.plot(np.arange(2)+(i-1)*.13,vals,ls='',marker=m,c=col,ms=6,label=['32 modes','64 modes','Fine 3D'][i])
b.axhline(.23,color='0.42',ls='--',lw=1,label='Limit');b.set_xticks([0,1],['Earlier case','New case']);b.set(xlim=(-.47,1.44),ylim=(.2268,.2364),ylabel='Maximum reversal excursion, P')
b.set_title('(b)  Two false alarms revisited',loc='left',fontweight='bold',fontsize=10)
b.legend(fontsize=7.4,loc='upper right',frameon=False)
fig.tight_layout(w_pad=2.0);fig.savefig(root/'results'/'Wall_conduction.pdf',bbox_inches='tight');fig.savefig(root/'results'/'Wall_conduction.png',dpi=230,bbox_inches='tight')

