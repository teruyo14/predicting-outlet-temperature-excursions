"""Draw the two pulsation-transfer figures from archived numerical histories."""
from pathlib import Path
import csv, io, zipfile, shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
D=Path(__file__).resolve().parent;R=D.parent;O=D/'derived'
def rows(name):return list(csv.DictReader((O/(name+'.csv')).open()))
def get(z,n,k):
    with np.load(io.BytesIO(z.read(n))) as v:return v[k].copy()
def write(fig,n,tag):
    p=O/f'Fig{n}.pdf';fig.savefig(p);fig.savefig(O/f'Fig{n}.png',dpi=160)
    if (R/'manuscripts').is_dir():
        shutil.copyfile(p,R/'manuscripts/jfm/figures'/p.name);shutil.copyfile(p,R/'manuscripts/prf/figures'/(tag+'.pdf'))
    plt.close(fig)
lags=np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5])
plt.rcParams.update({'font.size':8.5,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False})
teal='#175c77';red='#ad492c';black='#233b45';gold='#9b6227'
s=rows('summary')
def hits(m,w):return next(int(q['hits']) for q in s if q['grid']=='gpu32' and q['model']==m and q['waveform']==w and q['selection']=='all')
with zipfile.ZipFile(D/'R74_CPU_reference.zip') as cpu,zipfile.ZipFile(D/'R74_Colab_Inputs.zip') as inp,zipfile.ZipFile(D/'Rotating_Duct_R74_GPU_Results.zip') as z:
    fig,ax=plt.subplots(1,3,figsize=(7.15,2.65),layout='constrained')
    a=ax[0]
    for k,m in enumerate(['phase','discharge','shift','mean']):
        v=[hits(m,w)/512*100 for w in ('sine','two_harmonics')]
        a.plot(v,[k-.1,k+.1],color='#8995a2',lw=.8)
        a.plot(v[0],k-.1,'o',ms=4,c=teal);a.plot(v[1],k+.1,'^',ms=4,c=red)
    a.set(yticks=range(4),yticklabels=['Phase','Flow rate','Translated','Mean'],ylim=(3.6,-.6),xlim=(-2,105),xticks=[0,50,100],xlabel='Correct interval (%)')
    a.legend([Line2D([],[],ls='',marker='o',ms=4,c=teal),Line2D([],[],ls='',marker='^',ms=4,c=red)],['One harmonic','Two harmonics'],fontsize=6.4,loc='center',bbox_to_anchor=(.46,.51),handlelength=1)
    a.set_title('(a) Interval selection',loc='left',fontweight='bold',fontsize=9)
    for a,sign,tag in zip(ax[1:],['-4','+4'],['(b)','(c)']):
        name='A4_P2_Re9_E45_H0_R'+sign
        for y,ls,col,lab in [(get(cpu,'reversal/gpu48_'+sign+'.npz','y'),'-',black,'48 cells'),(get(inp,'forecasts/'+name+'.npz','phase')[1],'--',red,'32 modes')]:
            idx=next(i for i in range(1,len(y)-1) if y[i]<0 and y[i-1]>y[i]<y[i+1]);a.plot(np.arange(len(y))/64,y,ls,c=col,lw=1.15,label=lab)
            a.plot(idx/64,y[idx],'o' if lab=='48 cells' else '+',ms=5,mfc='none',mec=col,mew=1.2)
        a.set(xlim=(.30,1.18),ylim=(-.159,-.053),xlabel='Age / $t_0$');a.set_title(tag+'  $R='+sign+'$',loc='left',fontweight='bold',fontsize=9);a.yaxis.set_major_locator(MaxNLocator(4))
    ax[1].set_ylabel('Step response');ax[2].legend(fontsize=7,loc='upper right')
    write(fig,22,'forcing-transfer')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.15,3.05),layout='constrained')
    M=np.zeros((9,9),int)
    for v in rows('harmonic_pairs'):M[list(lags).index(float(v['best_sine'])),list(lags).index(float(v['best_harmonic']))]+=1
    from matplotlib.colors import PowerNorm
    a.imshow(M,cmap='Blues',norm=PowerNorm(.5,vmin=0,vmax=M.max()),interpolation='nearest')
    for i,j in zip(*np.nonzero(M)):a.text(j,i,str(M[i,j]),ha='center',va='center',fontsize=6.6,color='white' if M[i,j]>M.max()*.38 else black)
    label=[f'{x:g}' for x in lags]
    a.set(xticks=range(9),yticks=range(9),xticklabels=label,yticklabels=label,xlabel='Two-harmonic optimum / $t_0$',ylabel='Single-harmonic optimum / $t_0$')
    a.tick_params(axis='x',labelrotation=52,labelsize=6.5);a.tick_params(axis='y',labelsize=6.5)
    a.set_title('(a)  Matched changes in forcing',loc='left',fontweight='bold',fontsize=9)
    for h,col,fmt,lab in [(0,black,'o-','One harmonic, direct'),(35,teal,'s-','Two harmonics, direct')]:
        name=f'A4_P2_Re15_E20_H{h}_R-4';wave=get(z,f'raw/gpu32/{name}/phase00.npz','y')[1:];val=abs(wave).max(1)
        b.plot(lags,val,fmt,c=col,ms=3,lw=1.2,label=lab);k=val.argmax();b.plot(lags[k],val[k],'o',mfc='none',mec=col,ms=8,mew=1.)
    y=get(inp,'forecasts/'+name+'.npz','phase');curve=[]
    for l in lags:
        n=round(64*l);w=y[0].copy();w[n:]-=y[round(l*16/2)%16,:-n];curve.append(max(abs(w)))
    b.plot(lags,curve,'^--',ms=3,lw=1.1,c=red,label='Two harmonics, forecast')
    b.set(xlabel='Reversal interval / $t_0$',ylabel='Maximum absolute excursion',xticks=[.25,.5,.75,1,1.25,1.5])
    b.legend(fontsize=6.6,loc='best');b.set_title('(b)  Largest loss on reusing the interval',loc='left',fontweight='bold',fontsize=9)
    write(fig,23,'harmonic-transfer')
