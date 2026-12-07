"""Joint shape/lag optimization from predicted and 3D unit steps."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[1]
study=root/'optimal/results'
rows=json.loads((study/'score.json').read_text())
D=2*np.sin(.55)  # command amplitude in code/design.py
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.65,3.35))
cols=['#116685','#a13e23'];angles=np.linspace(-90,90,721)
weights=np.stack([np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))])
for row,col in zip(rows,cols):
    r=row['R'];m=row['model'];fine=row['fine'];direct=study/'direct'
    with np.load(direct/f'R{r:+d}_full_fine.npz') as f,np.load(direct/f'R{r:+d}_split_fine.npz') as s:
        g=np.column_stack([f['y'],s['y']])
    with np.load(study/'predicted'/m['file']) as f:gh=f['y']
    u=np.array(fine['weights']);s=g@u;ij=[s.argmin(),s.argmax()]
    a,b=axes
    a.plot(*g.T,color=col,lw=1.2,label=f'R = {r:+d}')
    a.plot(*g[ij].T,ls='--',color=col,lw=1.1)
    a.plot(*g[ij].T,ls='',marker='o',ms=4,mfc='white',mec=col)
    p=D*np.ptp(g@weights,axis=0);pm=D*np.ptp(gh@weights,axis=0)
    b.plot(angles,p,color=col,lw=1.5)
    # Every fourth degree shows fine/model agreement at print resolution.
    k=np.arange(0,len(angles),32)
    b.plot(angles[k],pm[k],ls='',marker='o',ms=2.6,mfc='white',mec=col,mew=.6)
    b.plot(m['angle_deg'],row['applied_P'],ls='',marker='v',color=col,ms=4.8)
a.set_aspect('equal',adjustable='datalim');a.set(xlabel=r'Full-ramp response $G_1$',ylabel=r'Opposed-heater response $G_2$')
a.legend(frameon=False,fontsize=7.2,loc='best')
a.set_title('(a)  Fine-grid outlet trajectories',loc='left',fontweight='bold',fontsize=9)
b.set(xlabel=r'Heater angle $\theta$ (degrees)',ylabel='Maximum reversal excursion',xlim=(-90,90))
b.axhline(.23,ls='--',c='.4',lw=.85);b.set_xticks([-90,-45,0,45,90])
b.set_title('(b)  Full family of unit-RMS heaters',loc='left',fontweight='bold',fontsize=9)
b.legend(handles=[Line2D([],[],color='.2',label='Fine 3D steps'),Line2D([],[],ls='',marker='o',mfc='white',mec='.25',ms=4,label='64 modes'),Line2D([],[],ls='',marker='v',color='.25',ms=4,label='Applied optimum')],frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.50,-.44),ncol=2)
fig.subplots_adjust(left=.092,right=.986,top=.90,bottom=.28,wspace=.36)
for ext in ['pdf','png']:fig.savefig(root/'results'/('Heater_shape_diameter.'+ext),dpi=215,bbox_inches='tight')

