"""Momentum cross-validation and threshold conditioning, using the manuscript styling."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from paper_style import BLUE,RED,TEAL,GRAY,INK,panel,save

HERE=Path(__file__).resolve().parent
def rows(name):
    with (HERE/'results'/name).open() as f:return list(csv.DictReader(f))
def mac_figure(book):
    fig,axes=plt.subplots(2,2,figsize=(8.05,5.35))
    fig.subplots_adjust(left=.098,right=.973,bottom=.10,top=.92,hspace=.65,wspace=.34)
    a,b,c,d=axes.ravel()
    mom=[r for r in rows('momentum.csv') if int(r['R'])==-4 and r['rel_axial']]
    h=np.array([int(r['h']) for r in mom])
    for key,col,marker,lab in [('rel_axial',BLUE,'o','Axial'),('rel_secondary',RED,'s','Secondary')]:
        a.semilogy(h,[100*float(r[key]) for r in mom],marker+'-',color=col,ms=4,label=lab)
    a.legend(fontsize=7);a.set(xticks=h,xlabel='Velocity cells per height',ylabel='Relative velocity difference (%)')
    panel(a,'a','MAC and D3Q27 velocity fields')
    bands=rows('bands.csv');g=[144,160,176,192]
    for source,col,line,marker,lab in [('LBM-CPU',BLUE,'-','o','D3Q27'),('MAC-CPU',RED,'--','s','MAC')]:
        sub=[r for r in bands if r['method']==source]
        b.plot(g,[1e3*float(r['margin']) for r in sub],line+marker,color=col,ms=4,mfc='white',label=lab)
        c.plot(g,[float(r['width']) for r in sub],line+marker,color=col,ms=4,mfc='white',label=lab)
    b.axhline(0,lw=.8,color=GRAY);b.legend(fontsize=7)
    b.set(xticks=g,xlabel='Streamwise thermal cells',ylabel=r'Signed margin ($\times 10^{-3}$)')
    panel(b,'b','Fixed return interval, 12.35')
    c.set(xticks=g,xlabel='Streamwise thermal cells',ylabel=r'Return-interval width / $t_0$')
    c.legend(fontsize=7);panel(c,'c','Width of the isolated band')
    ma=[r for r in rows('mach.csv') if r['h']=='64'];x=[float(r['mach'])**2 for r in ma];y=[float(r['p']) for r in ma]
    base=next(float(r['p']) for r in bands if r['method']=='MAC-CPU' and r['grid'].startswith('192x'))
    d.plot(x,[1e4*(v-base) for v in y],'-o',color=TEAL,ms=4)
    d.axhline(0,color=GRAY,lw=.8);d.set(xlabel='Maximum lattice Mach number squared',ylabel=r'$(p_{\mathrm{LBM}}-p_{\mathrm{MAC}})\times 10^4$')
    panel(d,'d','D3Q27 lattice-speed variation')
    save(fig,book,'Core_Figure_09.png')
