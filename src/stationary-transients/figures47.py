"""Draw the eight figures for the focused manuscript using the archived calculations."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from paper_style import style, save, panel, BLUE, RED, TEAL, GRAY, INK
from paper_fields import f45
from figures_delay import ports,actuator
from figures_l4 import plot13

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results/focused'
CODES={'C':np.array([2,-6,5,-4,4])/6,'D':np.array([-2,5,-4,6,-4])/6,'E':np.array([2,4,5,-6,-4])/6}
def read(file):
    with (DATA/file).open() as f:return list(csv.DictReader(f))
def filename(n):return f'Core_Figure_{n:02d}.png'
def twins(book):
    fig,axes=plt.subplots(2,2,figsize=(8.35,5.65))
    fig.subplots_adjust(left=.095,right=.98,top=.94,bottom=.12,wspace=.37,hspace=.62)
    a,b,c,d=axes.flat
    t=np.linspace(0,1,2001);part=np.minimum((5*t).astype(int),4);freq=np.linspace(0,18,1401)
    def spectrum(taps):
        return abs(freq*np.sinc(.1*freq)**2*(np.exp(-2j*np.pi*freq[:,None]*(np.arange(5)+.5)/5)@taps))**2
    scale=spectrum(CODES['C']).max();vals=np.linspace(-1,1,481)
    for k,color,ls in [('C',BLUE,'-'),('D',RED,'--'),('E',TEAL,'-.')]:
        taps=CODES[k];z=spectrum(taps)/scale
        if k!='E':a.plot(t,taps[part]*(1-abs(2*(5*t-part)-1)),ls,color=color,label=k)
        if k=='D':b.plot(freq[::41],z[::41],'o',ms=3.1,mfc='white',mec=RED,label='D')
        else:b.plot(freq,z,ls,color=color,lw=1.2,label=k)
        dist=np.mean([np.clip((vals-min(0,x))/abs(x),0,1) for x in taps],axis=0)
        if k=='E':c.plot(vals[::26],dist[::26],'o',ms=3.2,mec=TEAL,mfc='white',label=k)
        else:c.plot(vals,dist,ls,color=color,label=k)
    a.axhline(0,color=GRAY,lw=.6)
    a.scatter(np.arange(6)/5,np.zeros(6),s=12,facecolor='white',edgecolor=INK,zorder=5)
    a.set_xticks(np.arange(6)/5)
    a.set(xlabel='Age / transit time',ylabel='Step response  G');a.legend(ncol=2,fontsize=7)
    b.set(xlabel='Frequency × transit time',ylabel='Relative transfer power');b.legend(ncol=3,fontsize=7)
    c.set(xlabel='Signed response value',ylabel='Fraction of time at or below value');c.legend(fontsize=7)
    p2={r['code']:float(r['p2']) for r in read('twins.csv')};p3={r['code']:float(r['p3']) for r in read('three_jump.csv')}
    for x,k in enumerate('CDE'):
        d.plot(x-.08,p2[k]/p2['C'],'s',color=BLUE,label='Two jumps' if x==0 else None)
        d.plot(x+.08,p3[k]/p3['C'],'o',color=RED,label='Three jumps' if x==0 else None)
    d.axhline(1,color=GRAY,lw=.65,ls=':')
    d.set(xlim=(-.45,2.45),ylim=(-.09,1.19),xticks=[0,1,2],xticklabels=list('CDE'),xlabel='Heater design',ylabel='Probability relative to C')
    d.legend(fontsize=7,loc='lower right')
    for ax,k,title in zip(axes.flat,'abcd',['Single thermal response','Spectral comparison','Distribution of signed G','Exceedance at y = 1.87']):panel(ax,k,title)
    save(fig,book,filename(1))

def geometry(book):
    data=read('shape.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(8.35,3.45));fig.subplots_adjust(left=.1,right=.97,top=.9,bottom=.21,wspace=.42)
    for family,col,ls,n in [('ideal',RED,'--',2.5),('duct',BLUE,'-',1.5)]:
        eps=np.array(sorted({float(r['eps']) for r in data}))
        a.loglog(eps,eps**n,ls,color=col,lw=1.2,label=(r'Ideal, $\epsilon^{5/2}$' if family=='ideal' else r'Duct, $\epsilon^{3/2}$'))
        for code,m,fill in [('C','o','white'),('D','+','none')]:
            rows=[r for r in data if r['series']==family and r['code']==code]
            chosen=sorted([r for r in rows if family=='ideal' or (r['R']=='-2' and r['grid']=='96x64x32')],key=lambda r:float(r['eps']))
            # Alternate the markers to keep the predicted coincidence visible.
            sub=chosen[::2] if code=='C' else chosen[1::2]
            a.loglog([float(r['eps']) for r in sub],[float(r['prob'])/float(r['coefficient']) for r in sub],m,ms=4.8,color=col,mfc=fill)
            residual=[max(abs(float(r['prediction'])/float(r['prob'])-1)*100 for r in rows if float(r['eps'])==v) for v in eps]
            b.loglog(eps,residual,ls+m,color=col,ms=4.4,mfc=fill,label=f'{"Ideal" if family=="ideal" else "Duct"}, {code}')
    a.set(xlabel='Fractional temperature margin  ε',ylabel='Two-jump probability / K');a.legend(fontsize=7)
    b.set(xlabel='Fractional temperature margin  ε',ylabel='Maximum relative difference (%)');b.legend(fontsize=7)
    panel(a,'a','Peak geometry and exceedance');panel(b,'b','Local prediction versus integration')
    save(fig,book,filename(5))

from govern51.figures import focus, summary
from gpu52.figures import gpu_figure
from long53.figures import long_field
from mac54.figure import mac_figure

if __name__=='__main__':
    style()
    with PdfPages(ROOT/'release/TherMoFA_Thermal_Excursions_Figures.pdf',metadata={'Title':'Thermal excursions in a duct','Author':'68QA'}) as book:
        twins(book);f45(book,5,filename(2));ports(book);focus(book);actuator(book,filename(5));summary(book);gpu_figure(book);long_field(book);mac_figure(book)
