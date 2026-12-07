"""Render the revision-65 four-panel figure from archived predictions and references."""
from pathlib import Path
import sys,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1];res=root/'results';out=root/'figures';out.mkdir(exist_ok=True)
def read(n):return list(csv.DictReader((res/n).open()))
r=read('individual.csv');ss=read('shape_scores.csv');bands=read('bands.csv')
colors=['#116477','#b55632','#604aa0']
plt.rcParams.update({'font.size':9,'axes.linewidth':.7,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(2,2,figsize=(7.25,5.55));fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.94,hspace=.53,wspace=.36)
ax,bx,cx,dx=axes.ravel()
for col,mark,label,c in [('clock','x','Travel distance',colors[1]),('t_full32','o','32 modes',colors[0])]:
    x=[float(v['t_full']) for v in r];y=[float(v[col]) for v in r]
    ax.scatter(x,y,s=16,marker=mark,linewidths=.85,color=c,label=label,alpha=.8)
lo=min([float(v[k]) for k in ['clock','t_full','t_full32'] for v in r])-.02;hi=max([float(v[k]) for k in ['clock','t_full','t_full32'] for v in r])+.02
ax.plot([lo,hi],[lo,hi],':',color='.42');ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Direct peak time / $t_0$',ylabel='Predicted peak time / $t_0$')
ax.set_title('(a) Full-length heater',loc='left',fontweight='semibold');ax.legend(loc='upper left',fontsize=7.8,frameon=False)
for rows,c,m,l,xx,yy in [(r,colors[0],'o','Equal halves','ceiling','ceiling32'),(ss,colors[2],'D','New profiles','P','pred_P')]:
    bx.scatter([float(z[xx]) for z in rows],[float(z[yy]) for z in rows],s=17,marker=m,color=c,facecolor='none' if m=='D' else c,linewidth=.9,label=l)
lo=min([float(z['P']) for z in ss]+[float(z['ceiling']) for z in r])*.91;hi=max([float(z['pred_P']) for z in ss]+[float(z['ceiling32']) for z in r]+[float(z['P']) for z in ss]+[float(z['ceiling']) for z in r])*1.05
bx.plot([lo,hi],[lo,hi],':',color='.42');bx.axvline(.23,color='.65',lw=.7);bx.axhline(.23,color='.65',lw=.7);bx.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Direct maximum excursion',ylabel='Predicted maximum excursion')
bx.set_title('(b) Reversal amplitude',loc='left',fontweight='semibold');bx.legend(fontsize=7.8,frameon=False)
target=json.loads((root/'shapes/prediction_lock.json').read_text())['rows']
for title,c,n in [('1/4',colors[0],'quarter'),('3/4',colors[1],'threequarter'),('cosine',colors[2],'cosine')]:
    z=next(y for y in target if y['i']==15 and y['sign']==1 and y['profile']==n)
    with np.load(root/'shapes/predicted'/z['path']) as f:cx.plot(f['t'],f['y'],c=c,lw=1,ls='--')
    with np.load(root/'shapes/direct'/(z['case']+f'_+1_{n}_medium.npz')) as f:cx.plot(f['t'],f['y'],c=c,label=title,lw=1.25)
cx.axhline(0,color='.7',lw=.6);cx.set(xlabel='Step age / $t_0$',ylabel='Mixed outlet response',xlim=(0,3));cx.legend(loc='best',ncol=3,fontsize=7.5,handlelength=1,frameon=False,columnspacing=.8)
cx.set_title('(c) Heater-profile transfer',loc='left',fontweight='semibold')
near_shape=next(z for z in ss if z['profile']=='threequarter' and 'Re16' in z['case'] and z['sign']=='-1')
near=next(v.copy() for v in r if v['case']==near_shape['case'] and int(v['R'])<0)
near['ceiling32']=near_shape['pred_P'];near['ceiling']=near_shape['P']
stem=near_shape['case']+'_-'+'1_threequarter'
def env_at(t,y):
    step=round(1/(160*(t[1]-t[0])));ans=[0.]
    for i in range(1,641):
        j=step*i
        ans.append(2*np.sin(.55)*max(abs(y[:j]).max(),abs(y[j:]-y[:-j]).max(),abs(y[-1]-y[-j:]).max()))
    return np.arange(len(ans))/160,ans
for style,folder,color,label in [('solid','direct',colors[0],'Direct'),('dashed','predicted',colors[1],'32 modes')]:
    name=stem+('_medium.npz' if folder=='direct' else '.npz')
    with np.load(root/'shapes'/folder/name) as f:xx,yy=env_at(f['t'],f['y'])
    dx.plot(xx,yy,ls=style,c=color,lw=1.3,label=label)
dx.axhline(.23,c='.35',ls=':',lw=.9,label='Limit 0.23');dx.set(xlabel='Reversal interval / $t_0$',ylabel='Maximum excursion',xlim=(0,4));dx.legend(loc='lower right',fontsize=7.5,frameon=False)
dx.set_title('(d) A near-threshold reversal',loc='left',fontweight='semibold')
for x in axes.ravel():x.spines[['top','right']].set_visible(False);x.tick_params(labelsize=8)
fig.savefig(out/'Flow_wall_transfer.pdf');fig.savefig(out/'Flow_wall_transfer.png',dpi=200);plt.close(fig)
(out/'example.json').write_text(json.dumps(near,indent=2)+'\n')

