"""Directly integrated spatial fields and the measured width of the long-return band."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from paper_style import BLUE,RED,TEAL,GRAY,INK,panel,save
from field_plates import cm,cut
D=Path(__file__).resolve().parent
def table(name):
    with (D/'results'/name).open() as f:return list(csv.DictReader(f))
def long_field(book):
    with ZipFile(D/'PRFluids_LongInterval_GPU_results.zip') as z:
        with np.load(BytesIO(z.read('192x144x72_R-4_C0.3_remote_-1_frame_2706.npz'))) as f:field=f['field']
    nx,nz,ny=field.shape;fluid=field[:,:,2:]
    # Coarsen display only. Keep the solver's two conducting layers separate.
    wall=field[:,:,:2].reshape(nx//2,2,nz//2,2,2).mean((1,3))
    cells=fluid.reshape(nx//2,2,nz//2,2,(ny-2)//2,2).mean((1,3,5))
    display=np.concatenate((wall,cells),axis=2)
    fig=plt.figure(figsize=(8.45,5.55))
    a=fig.add_axes([.045,.62,.53,.27]);b=fig.add_axes([.65,.62,.31,.27])
    norm=TwoSlopeNorm(0.,vmin=-1.05,vmax=.48)
    cut(a,display,norm)
    panel(a,'a','Temperature in the fluid and conducting wall')
    b.imshow(fluid[-1].T,origin='lower',extent=[0,3,0,1],aspect='equal',cmap=cm,norm=norm)
    b.contour((np.arange(nz)+.5)*3/nz,(np.arange(ny-2)+.5)/(ny-2),fluid[-1].T,levels=[-.6259196744110879],colors='white',linewidths=.85)
    b.set(xticks=[0,1,2,3],yticks=[0,1],xlabel='$z/H$',ylabel='$y/H$')
    panel(b,'b','Outlet face at the peak')
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.15,.55,.37,.018]),orientation='horizontal')
    cb.set_ticks([-1.,-.5,0,.4]);cb.set_label(r'Local temperature, $T^{\prime}/\Delta T_0$',fontsize=7.8,labelpad=1)
    c=fig.add_axes([.092,.108,.372,.29]);d=fig.add_axes([.593,.108,.370,.29])
    tt=table('traces.csv');limit=.6259196744110879
    for grid,color,ls,lab in [('176x128x64',GRAY,'--','176 × 128 × 64'),('192x144x72',BLUE,'-','192 × 144 × 72')]:
        sub=[x for x in tt if x['grid']==grid and 16.85<=float(x['time'])<=16.975]
        c.plot([float(x['time']) for x in sub],[(abs(float(x['Y']))-limit)*1000 for x in sub],ls+'o',color=color,ms=2.5,lw=1.2,label=lab)
    c.axhline(0,color=INK,lw=.85);c.set(xlabel='Time / $t_0$',ylabel=r'Excess over limit ($\times 10^{-3}$)')
    c.legend(fontsize=6.6,loc='lower center');panel(c,'c','Duration at the prescribed return interval')
    mm=table('moments.csv');qs=sorted({float(v['q']) for v in mm});x=np.linspace(0,1,181)
    d.plot(x,np.sqrt(1-x*x),color=INK,lw=1.3,label='Quadratic prediction')
    for grid,color,mark,off in [('176x128x64',TEAL,'o',-.009),('192x144x72',RED,'s',.009)]:
        w0=max(float(v['pred_half']) for v in mm if v['grid']==grid)
        for q in qs:
            vals=[float(r['actual_half'] or 0)/w0 for r in mm if float(r['q'])==q and r['grid']==grid]
            v=np.median(vals);d.errorbar(q+off,v,[[v-min(vals)],[max(vals)-v]],fmt=mark,ms=3.2,mfc='white',mec=color,color=color,lw=.8,capsize=2,label=grid.replace('x',' × ') if q==0 else None)
    d.set(xlabel='Normalized actuator spread  $q$',ylabel='Band half-width / predicted initial half-width',ylim=(-.055,1.1),xlim=(-.04,1.24))
    d.legend(fontsize=6.4,loc='lower left');panel(d,'d','Independent delays on the two components')
    save(fig,book,'Core_Figure_08.png')
