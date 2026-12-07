"""GPU production figures from the returned L4 data and the archived CPU readout study."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import matplotlib.pyplot as plt
from paper_style import BLUE, RED, TEAL, GRAY, INK, panel, save

S=Path(__file__).parent/'results/l4'
def rows(name):
    with (S/name).open() as f:return list(csv.DictReader(f))
def recorded(archive,rotation):
    with np.load(BytesIO(archive.read(f'single_center_R{rotation}.npz'))) as f:return f['g']
def plot11(book):
    fig,axes=plt.subplots(2,2,figsize=(8.35,6.05))
    fig.subplots_adjust(left=.10,right=.975,top=.93,bottom=.10,wspace=.40,hspace=.55)
    a,b,c,d=axes.flat
    with ZipFile(S/'PRFluids_A100_PRODUCTION_results.zip') as archive:
        for r,color,ls in ((0,INK,'-'),(-4,BLUE,'--'),(4,RED,'-.')):
            g=recorded(archive,r);a.plot(np.arange(len(g))/80,g,color=color,ls=ls,label=f'R = {r:g}')
    a.set(xlim=(0,2.0),xlabel='Time  t/t₀',ylabel='Outlet response  g');a.legend(fontsize=7)
    ob=[r for r in rows('threshold_audit.csv') if r['scheme']=='centered' and r['code']=='D']
    for spec,col,marker,label in [('fixed',BLUE,'s','L4 nonrotating'),('cpu_absolute',RED,'o','Frozen CPU'),('recalibrated',GRAY,'^','Each rotation')]:
        z=sorted((float(r['R']),float(r['ratio'])) for r in ob if r['threshold']==spec)
        x,y=np.array(z).T;b.plot(x,y,'-'+marker,ms=3.5,color=col,label=label)
    b.axhline(1,ls=':',lw=.85,color=INK);b.set(xlabel='Signed rotation  R',ylabel='Two-jump limit / specification');b.legend(fontsize=7)
    for scheme,col in [('centered',BLUE),('upwind',RED)]:
        source=sorted([r for r in rows('orders.csv') if r['scheme']==scheme],key=lambda r:float(r['R_lo']))
        for field,mark,ls in [('even','s','-'),('odd','o','--')]:
            c.plot([float(r['R_lo']) for r in source],[float(r[field+'_order']) for r in source],ls+mark,ms=3.5,color=col,label=f'{scheme.capitalize()}, {field}')
    c.set(xscale='log',xticks=[1/32,1/16,1/8],xticklabels=['1/32','1/16','1/8'],ylim=(.82,2.1),xlabel='Lower rotation in pair  |R|',ylabel='Effective exponent');c.minorticks_off();c.legend(fontsize=6.8,ncol=2,loc='center')
    for spec,col,m,lab in [('within_grid',BLUE,'s','L4 nonrotating'),('cpu_absolute',RED,'o','Frozen CPU')]:
        z=sorted((float(r['R']),float(r['P2'])) for r in rows('two_event.csv') if r['series']=='sampled' and r['threshold']==spec)
        x,y=np.array(z).T;y[y==0]=np.nan;d.semilogy(x,y,'-'+m,ms=3.6,color=col,label=lab)
    d.set(xlabel='Signed rotation  R',ylabel='Two-event probability  P₂');d.legend(fontsize=7)
    for ax,k,title in zip(axes.flat,'abcd',['One heated wall','Threshold conventions','Two identical conducting walls','Conditional exceedance for D']):panel(ax,k,title)
    save(fig,book,11)

def plot12(book):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.35,3.55))
    fig.subplots_adjust(left=.11,right=.97,top=.90,bottom=.19,wspace=.36)
    # The maximum in the time window shown comes from the same-sign branch.
    # Build the delayed D response on each native time grid, keeping the two weak tails.
    with ZipFile(S/'PRFluids_A100_PRODUCTION_results.zip') as arc:fixed_cut=1.87*max(recorded(arc,0))
    for typ,col,ls in [('dense',BLUE,'-'),('half_step',TEAL,'--'),('sampled',RED,'o')]:
        if typ=='sampled':
            with ZipFile(S/'PRFluids_A100_PRODUCTION_results.zip') as arc:g=recorded(arc,-2)
            dt=1/80
        else:
            den=1 if typ=='dense' else 2
            a0=np.load(S/f'dense_R-2_div{den}.npz');g=a0['g'];dt=float(a0['dt'])
        indices=np.arange(round(12.55/dt),round(12.64/dt)+1)
        rate=np.zeros(len(indices));lag=round(4/dt)
        for j,coef in enumerate((-2,5,-4,6,-4)):
            ix=indices-j*lag;ok=(ix>=0)&(ix<len(g));rate[ok]+=coef/6*g[ix[ok]]
        label={'sampled':'L4 saved samples','dense':'Every integration step','half_step':'Half integration step'}[typ]
        a.plot(indices*dt,2*np.sin(1.1)*abs(rate)/fixed_cut,ls,color=col,ms=4,label=label)
    a.axhline(1,color=INK,lw=.85,ls=':');a.set(xlim=(12.566,12.623),ylim=(.9975,1.00075),xlabel='Jump age  t/t₀',ylabel='Same-sign amplitude / specification')
    a.ticklabel_format(useOffset=False);a.legend(fontsize=7,loc='lower center')
    onset=rows('onset_l4.csv')
    for typ,col,mark,ls,lab in [('sampled',RED,'o','-','L4 saved samples'),('dense',BLUE,'s','-','Every integration step'),('half_step',TEAL,'+','--','Half integration step')]:
        pts=sorted([r for r in onset if r['series']==typ],key=lambda r:float(r['eps']))
        x=[float(r['eps']) for r in pts];y=1e3*np.array([float(r['normalized']) for r in pts])
        b.semilogx(x,y,ls+mark,ms=4,color=col,label=lab)
    theory=float(next(r for r in onset if r['series']=='half_step')['local_smooth_coefficient'])
    b.axhline(1e3*theory,ls=':',color=INK,lw=1.2,label='From peak curvature')
    b.set(xlabel='Fractional margin  ε',ylabel=r'$10^3 P_2 / \epsilon^{3/2}$');b.legend(fontsize=7)
    panel(a,'a','Resolving the two-jump maximum, R = −2')
    panel(b,'b','Two-event probability near the maximum')
    save(fig,book,12)

def plot13(book,export=None,matched=False):
    from field_plates import cut, cm
    from matplotlib.colors import Normalize
    fig = plt.figure(figsize=(8.35, 5.75))
    grid = fig.add_gridspec(2, 2, left=.10, right=.97, bottom=.13, top=.91,
                           height_ratios=[.82, 1.3], hspace=.67, wspace=.35)
    field_file=S.parent/'focused/gap_transport_fields.npz' if matched else S/'field_t060.npz'
    with np.load(field_file) as data:
        if matched:
            differences=[data['change_'+k] for k in ('t60','t70')]
            profiles=[data['profiles_'+k] for k in ('t60','t70')]
            conditions=['t = 0.60 $t_0$','t = 0.70 $t_0$']
            color_label='Local temperature difference  (positive − negative rotation) / ΔTref'
        else:
            differences=[data[f'T{r}']-data['T0'] for r in (-2,4)]
            profiles=[data[f'profiles{r}'] for r in (-2,4)]
            conditions=['R = −2','R = +4']
            color_label='Local temperature difference  (Tᵣ − T₀) / ΔTref'
        limit=max(np.max(abs(v)) for v in differences)
        color_norm=Normalize(vmin=-limit,vmax=limit)
        x=(np.arange(len(differences[0]))+.5)/len(differences[0])
        ymin, ymax = min(p.min() for p in profiles), max(p.max() for p in profiles)
        for k,cond in enumerate(conditions):
            top = fig.add_subplot(grid[0,k])
            cut(top,differences[k],color_norm)
            panel(top, 'ab'[k], f'Local temperature change, {cond}')
            a = fig.add_subplot(grid[1,k]); a.axhline(0, ls=':', lw=.8, color=GRAY)
            for y,label,color,ls in zip(profiles[k],['Total','Temperature field','Flux weights'],[INK,RED,BLUE],['-','--','-.']):
                a.plot(x, y, color=color, ls=ls, label=label)
            margin = .08*(ymax-ymin)
            a.set(xlim=(0,1), ylim=(ymin-margin,ymax+margin), xlabel='Axial position  x/L', ylabel='Change in mixed temperature')
            if k==0: a.legend(fontsize=7)
            panel(a, 'cd'[k], f'Section average, {cond}')
        ticks = [-limit, -limit/2, 0, limit/2, limit]
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=color_norm,cmap=cm), cax=fig.add_axes([.32,.595,.42,.019]), orientation='horizontal',ticks=ticks)
        bar.set_ticks(ticks, labels=[f'{v:.2f}'.replace('-','−') for v in ticks])
        bar.ax.tick_params(labelsize=7,pad=1,length=2)
        bar.set_label(color_label,fontsize=8,labelpad=1)
    save(fig,book,export or 13)
