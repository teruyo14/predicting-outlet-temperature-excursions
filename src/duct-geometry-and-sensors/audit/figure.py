"""Programmatic four-panel figure assembled from the locked predictions and raw reference scores."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results'
def read(p):return list(csv.DictReader(p.open()))
g=read(out/'gaps.csv');s=[v for v in read(out/'scores.csv') if v['shape']=='split'];n=read(ROOT/'near/results/scores.csv');q=read(ROOT/'parity/results/scores.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(7.8,5.9));blue='#0a607d';red='#a94523';ink='#30343a';teal='#087966';grey='#9198a0'
a,b,c,d=axes.flat
for ax,title in zip(axes.flat,['(a)  Rotation gap of the full ramp','(b)  Excursion error of the split heater','(c)  Eight heaters near the limit','(d)  Composite load, three outlet readings']):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=9.6)
for i,r in enumerate(g):
    a.plot([i,i],[float(r['gap']),float(r['gap64'])],color='0.75')
    a.plot(i,float(r['gap']),marker='o',ms=6,color=ink,ls='')
    a.plot(i,float(r['gap64']),marker='D',ms=4,mfc='white',mec=blue,ls='')
a.set_xticks([.5,2.5,4.5,6.5],['25 / 0.1','25 / 0.4','75 / 0.1','75 / 0.4'])
a.set(xlabel='Length / wall depth (both in H)',ylabel=r'$(t_{p,+}-t_{p,-})/t_0$')
a.legend(handles=[Line2D([],[],marker='o',ls='',color=ink,label='3D'),Line2D([],[],marker='D',mfc='white',mec=blue,ls='',label='64 modes')],frameon=False,fontsize=7)
for i,x in enumerate(s):
    err=[100*(float(x['P'+k])-float(x['P']))/float(x['P']) for k in ('32','64')]
    b.plot([i,i],err,color='0.78',lw=1);b.plot(i,err[0],marker='^',ls='',c=red,ms=4);b.plot(i,err[1],marker='o',ls='',c=blue,ms=4)
b.axhline(0,color='.4',lw=.75)
b.set_xticks([1.5,5.5,9.5,13.5],['25 / 0.1','25 / 0.4','75 / 0.1','75 / 0.4'])
b.set(xlabel='Length / wall depth (both in H)',ylabel='Signed error in P (%)')
b.legend(handles=[Line2D([],[],marker='^',ls='',color=red,label='32 modes'),Line2D([],[],marker='o',ls='',color=blue,label='64 modes')],frameon=False,fontsize=7)
for i,x in enumerate(n):
    centre=(float(x['P64'])-.23)*1000;guard=1000*float(x['guard'])
    c.plot([i,i],[centre-guard,centre+guard],color=blue,lw=1)
    c.plot(i,centre,marker='o',mec=blue,mfc='white',ms=4);c.plot(i+.11,1000*(float(x['fine'])-.23),marker='x',color=ink,ms=5)
c.axhline(0,color='0.4',ls='--',lw=.8);c.axvline(3.5,color='0.83',lw=.7);c.set_xticks([1.5,5.5],['R = −4','R = +4']);c.set(ylabel=r'$(P-0.23)\times 10^3$',xlabel='Four target margins at each rotation')
c.legend(handles=[Line2D([],[],marker='o',mfc='white',color=blue,label='64 modes, with band'),Line2D([],[],marker='x',ls='',color=ink,label='Fine 3D')],frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.50,-.24))
com=[v for v in q if v['load']=='mixed'];xs=['bulk','left','right']
for j,(ch,col,mark) in enumerate(zip(xs,[ink,red,blue],['o','^','s'])):
    vals=[float(v['P']) for v in com if v['sensor']==ch];d.plot(np.arange(4)+(j-1)*.15,vals,ls='',marker=mark,c=col,label=['Bulk','Left half','Right half'][j],ms=5)
d.axhline(.23,color='0.4',ls='--',lw=.8)
d.set_xticks(np.arange(4),['40 / −4','40 / +4','70 / −4','70 / +4']);d.set(xlabel='Length in H / signed rotation',ylabel='3D maximum reversal excursion')
d.legend(frameon=False,fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(.49,-.24))
for ax in [a,b]:
    for i in (np.array([1.5,3.5,5.5]) if ax is a else np.array([3.5,7.5,11.5])):ax.axvline(i,color='0.89',lw=.6,zorder=-3)
fig.subplots_adjust(wspace=.38,hspace=.50,left=.095,right=.986,top=.947,bottom=.14)
fig.savefig(out/'Geometry_and_observation.pdf',bbox_inches='tight');fig.savefig(out/'Geometry_and_observation.png',bbox_inches='tight',dpi=230)

