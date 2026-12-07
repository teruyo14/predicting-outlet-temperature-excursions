from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]
out = root/'figures'
out.mkdir(exist_ok=True)
from paper_style import style, BLUE, RED, GRAY, TEAL, INK, panel
style()
with ZipFile(root/'gpu/PRFluids_LongInterval_GPU_results.zip') as z:
    def read(name):
        with np.load(BytesIO(z.read('192x144x72_R-4_C0.3_'+name+'_-1.npz'))) as v:
            return v['time'], v['g']
    t,g = read('tilt')
    tr,y = read('remote')
fig, ax = plt.subplots(2,2,figsize=(7.15,3.95))
fig.subplots_adjust(left=.105,right=.98,bottom=.11,top=.94,wspace=.36,hspace=.71)
a,b,c,e=ax.flat
a.set_xlim(-.07,1.08); a.set_ylim(-.48,1.25); a.axis('off')
a.add_patch(Rectangle((0,0),1,.64,ec=INK,fc='#eef4f8',lw=.8))
a.add_patch(Rectangle((0,-.16),1,.16,ec=INK,fc='#c9b7a5',lw=.8))
a.annotate('',xy=(.68,.34),xytext=(.25,.34),arrowprops=dict(arrowstyle='->',color=BLUE,lw=1.4))
a.text(.45,.40,'Flow',ha='center',fontsize=8)
a.text(.50,.76,r'$L=50H,\quad W=3H$',ha='center',fontsize=8)
a.text(0,-.32,'Conducting wall',fontsize=8,va='center')
a.text(.99,-.32,r'Outlet $Y(t)$',ha='right',fontsize=8,va='center')
panel(a,'a','Heated duct')
panel(b,'b','Response to one spatial redistribution')
b.plot(t,g,color=BLUE,lw=1.5); b.set(xlim=(0,2.5),ylim=(0,.435),xlabel=r'Time / $t_0$',ylabel=r'Step response $g$'); b.set_yticks([0,.2,.4])
s=np.array([0,4,8,12,16.35]); taps=np.array([-2,5,-4,6,-4])/6
panel(c,'c','Two commands on the same clock')
for times,vals,col,m,delta,label in [(s,taps,BLUE,'o',.045,'First'),(s+12.35,-taps,RED,'x',-.045,'Return')]:
    c.vlines(times+delta,0,vals,color=col,lw=1.)
    c.plot(times+delta,vals,m,color=col,ms=3.5,label=label)
c.axhline(0,color=GRAY,lw=.6); c.set(xlabel=r'Component start time / $t_0$',ylabel='Step coefficient',xlim=(-1,30),ylim=(-1.15,1.13))
c.legend(loc='upper right',fontsize=6.8,ncol=2,handlelength=.8,columnspacing=.6,handletextpad=.25)
panel(e,'d','Two negative arrivals at the outlet')
d=2*np.sin(.55); limit=.6259196744110879
ts=np.linspace(16.58,17.26,801); interp=lambda x: np.interp(x,t,g,left=0,right=0)
e.plot(ts,-d*(5/6)*interp(ts-16.35),ls='--',color=GRAY,lw=1.1,label='Second, reversed')
e.plot(ts,-d*(4/6)*interp(ts-16.35),ls='-.',color=TEAL,lw=1.15,label='Fifth')
e.plot(tr,y,color=BLUE,lw=1.45,label='Full direct solution')
e.axhline(-limit,color=RED,lw=.9,ls=':',label=r'$-y_\ast$')
e.set(xlim=(16.58,17.26),ylim=(-.68,-.03),xlabel=r'Time / $t_0$',ylabel='Outlet deviation')
e.legend(loc='upper center',ncol=2,columnspacing=.8,handlelength=1.35,handletextpad=.35,fontsize=6.45)
fig.savefig(out/'protocol.pdf',bbox_inches='tight',pad_inches=.055)
