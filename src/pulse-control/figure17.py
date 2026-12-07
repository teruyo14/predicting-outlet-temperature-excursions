"""Outlet face at the applied left-peak interval and the associated three time histories."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'inputs';out=ROOT/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
with np.load(folder/'figure17_field.npz') as z:T=z['outlet'].T;time=float(z['time'])
with np.load(folder/'figure17_return.npz') as z:t=z['t'];curves={k:z[k] for k in ('left','bulk','right')};lag=float(z['lag'])
fig,(a,b)=plt.subplots(1,2,figsize=(7.85,3.3),gridspec_kw={'width_ratios':[1.04,1]})
a.set_title('(a)  Outlet-face temperature',loc='left',fontsize=10,fontweight='bold')
if T.min()<0<T.max():
    cmap='RdBu_r';norm=TwoSlopeNorm(vmin=T.min(),vcenter=0.,vmax=T.max())
else:
    cmap='cividis';norm=None
im=a.imshow(T,origin='lower',extent=[0,2.5,0,1],aspect='equal',interpolation='nearest',cmap=cmap,norm=norm)
a.axvline(1.25,color='#252525',ls='--',lw=1.1)
a.set_xticks([0,.625,1.25,1.875,2.5],['0','0.625','1.25','1.875','2.5']);a.set(xlabel='Spanwise position, z/H',ylabel='Height, y/H')
cb=fig.colorbar(im,ax=a,orientation='horizontal',fraction=.08,pad=.25,aspect=26);cb.set_label(r"Fluid temperature perturbation / $\Delta T_0$")
b.set_title('(b)  Discharge-weighted readings',loc='left',fontsize=10,fontweight='bold')
for k,col,ls in [('left','#ae461d','-'),('bulk','#222222','--'),('right','#155f82','-.')]:
    mask=t<=2.5;b.plot(t[mask],curves[k][mask],color=col,ls=ls,label=k.capitalize(),lw=1.55)
    b.plot(time,np.interp(time,t,curves[k]),marker='o',ms=4,color=col)
b.axhline(.23,color='#73777b',ls=':',lw=1);b.text(2.46,.232,'0.23',color='#4c5053',ha='right',va='bottom',fontsize=7)
b.axvline(lag,color='.7',lw=.7,ls=':');b.set(xlim=(0,2.5),xlabel=r'Time, $t/t_0$',ylabel=r'Outlet temperature, $Y$')
b.legend(loc='lower right',fontsize=8,frameon=False);fig.subplots_adjust(wspace=.36,left=.085,right=.985,top=.91,bottom=.19)
fig.savefig(out/'Half_outlet_field.pdf',bbox_inches='tight');fig.savefig(out/'Half_outlet_field.png',bbox_inches='tight',dpi=240)

