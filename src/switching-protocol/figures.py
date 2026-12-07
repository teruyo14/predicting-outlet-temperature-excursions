"""Plot the spectrum and relabel two field plots using their original numerical archive."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from phase_spectrum import CODES,power,waveform
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results'
def spectrum():
    colors=['#13558a','#a44822','#00756f']
    fig,axes=plt.subplots(2,2,figsize=(8.2,5.35),layout='constrained')
    a,b,c,d=axes.flat
    f=np.unique(np.r_[np.linspace(0,18,1401),5,10,15]);x=np.linspace(0,1,1201)
    S=np.max(abs(power(np.linspace(0,18,1401),CODES['C']))**2)
    vals=np.linspace(-1,1,481)
    for i,(n,taps) in enumerate(CODES.items()):
        col=colors[i];ls=['-','--','-.'][i]
        spec=abs(power(f,taps))**2/S;spec[(f==0)|(f==10)]=0
        if i<2:a.plot(x,waveform(x,taps),ls,c=col,label=n)
        if i==1:b.plot(f[::43],spec[::43],'o',ms=3,mec=col,mfc='white',label=n)
        else:b.plot(f,spec,ls,c=col,lw=1.2,label=n)
        dist=np.mean([np.clip((vals-min(0,z))/abs(z),0,1) for z in taps],axis=0)
        if i==2:c.plot(vals[::28],dist[::28],'o',ms=3,mec=col,mfc='white',label=n)
        else:c.plot(vals,dist,ls,c=col,label=n)
    a.axhline(0,color='gray',lw=.55,zorder=0)
    a.plot(np.arange(6)/5,np.zeros(6),'o',ms=3.5,mec='#333333',mfc='white',zorder=5)
    F=np.array([5.,15.]);b.scatter(F,abs(power(F,CODES['C']))**2/S,s=24,facecolor='white',edgecolor='black',zorder=10)
    b.set_yscale('symlog',linthresh=1e-5,linscale=.6)
    b.set_ylim(-.0000008,4);b.set_yticks([0,1e-4,1e-2,1],labels=['0',r'$10^{-4}$',r'$10^{-2}$','1'])
    b.set_xticks([0,5,10,15,18]);b.legend(ncol=3,fontsize=8,loc='upper right',frameon=True)
    table={r['code']:float(r['p3']) for r in csv.DictReader((ROOT/'inputs/three_jump.csv').open())}
    for i,k in enumerate('CDE'):
        d.plot(i-.065,[1,0,1][i],'s',color=colors[0],label='Two jumps' if i==0 else None)
        d.plot(i+.065,table[k]/table['C'],'o',color=colors[1],label='Three jumps' if i==0 else None)
    d.axhline(1,ls=':',lw=.7,c='gray');d.set_xticks([0,1,2],labels=list('CDE'));d.set(xlim=(-.45,2.45),ylim=(-.07,1.15))
    for ax,title,xlabel,ylabel in zip(axes.flat,['(a)  Single thermal response','(b)  Differentiated-response power','(c)  Distribution of signed response','(d)  Exceedance at level 1.87'],['Age / transit time','Frequency × transit time','Signed response value','Heater design'],['Step response','Relative power','Cumulative time fraction','Probability relative to C']):
        ax.set_title(title,loc='left',fontsize=10);ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.tick_params(labelsize=8)
        if ax is not b:ax.legend(fontsize=8,frameon=False)
    fig.savefig(OUT/'spectrum.pdf');fig.savefig(OUT/'spectrum.png',dpi=195);plt.close(fig)
def fields(archive):
    # Use the archived plotting routines including their field and outlet samples.
    from importlib.util import spec_from_file_location,module_from_spec
    import os
    paths=[archive/'plot',archive/'extended/transport41',archive/'extended/transport41/long53']
    os.environ['THERMAL_FIGURES']=str(OUT)
    sys.path[0:0]=[str(p) for p in paths]
    def load_plot(path,old,new):
        source=path.read_text();assert source.count(old)==1,old
        spec=spec_from_file_location('_fieldplate',path);mod=module_from_spec(spec)
        exec(compile(source.replace(old,new),str(path),'exec'),mod.__dict__)
        return mod
    mod=load_plot(paths[0]/'figures.py',r'cbar.ax.set_title(r"$T^{\prime}/\Delta T_0$",fontsize=9,pad=3)',r'fig.text(.305,.6875,r"Temperature change / $\Delta T_0$",fontsize=7.8,ha="right",va="center")')
    mod.fields()
    # Select the typography used by the archived long-interval figure.
    sys.path.insert(0,str(paths[1]));sys.modules.pop('paper_style',None);sys.modules.pop('field_plates',None)
    mod=load_plot(paths[2]/'figures.py',r'Local temperature, $T^{\prime}/\Delta T_0$',r'Temperature perturbation / $\Delta T_0$')
    import paper_style
    paper_style.style()
    mod.save=lambda fig,book,name:(book.savefig(fig,bbox_inches='tight',pad_inches=.09),plt.close(fig))
    with PdfPages(OUT/'baseline-field.pdf') as book:mod.long_field(book)
if __name__=='__main__':
    spectrum()
    if len(sys.argv)>1:fields(Path(sys.argv[1]).resolve())

