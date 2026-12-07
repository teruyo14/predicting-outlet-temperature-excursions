"""Journal plates from the computed volume arrays; common temperature and velocity scales."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import NullLocator
from field_plates import cut,snapshot,u,vol,tt,yy,cal,cm,norm
from field_iso import iso_view
from paper_style import style,panel,save,BLUE,RED,TEAL,GRAY,INK
R=Path(__file__).parent/'results';L=R/'lbm';F=R/'reflection'
COL={0:INK,4:RED,-4:BLUE}
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def trace(r,tag='fine',prefix=''):
    h={'medium':24,'fine':32,'ultra':48}[tag];return np.load(L/f'heat_{prefix}q27_h{h}_x1_r{r:g}_{tag}.npz')
def cb(fig,cax,cmap,znorm,lab,ticks):
    b=fig.colorbar(ScalarMappable(norm=znorm,cmap=cmap),cax=cax,orientation='horizontal',ticks=ticks)
    b.set_ticks(ticks,labels=[f'{v:g}'.replace('-','−') for v in ticks]);b.ax.xaxis.set_minor_locator(NullLocator());b.ax.tick_params(labelsize=7,pad=2,length=2);b.set_label(lab,labelpad=1,fontsize=8)
def f45(pdf,num,export=None):
    f=plt.figure(figsize=(8.35,6.2));outer=f.add_gridspec(3,2,left=.09,right=.965,top=.94,bottom=.21,hspace=.53,wspace=.30,height_ratios=[1,1,1.18])
    if num==4:cases=[(2,.3,'Linear'),(3,.3,'Cosine'),(2,1.05,'Linear'),(3,1.05,'Cosine')]
    else:cases=[(4,8.65,'C, two jumps'),(5,8.65,'D, two jumps'),(5,12.65,'D, two jumps'),(6,12.65,'D, three jumps')]
    for i,(c,t,name) in enumerate(cases):
        cell=outer[i//2,i%2].subgridspec(1,2,width_ratios=[4.8,1.4],wspace=.08)
        a=f.add_subplot(cell[0]);v=snapshot(t,c);cut(a,v);panel(a,'abcd'[i],f'{name},  t = {t:g}')
        z=f.add_subplot(cell[1]);z.imshow(v[-1,:,2:].T,origin='lower',extent=[0,3,0,1],interpolation='nearest',cmap=cm,norm=norm,aspect='equal');z.axis('off')
        if i==0:a.annotate('flow',xy=(.35,-.07),xytext=(.10,-.07),xycoords='axes fraction',fontsize=7,va='center',arrowprops=dict(arrowstyle='->',lw=.7,color=INK))
        z.set_title('outlet',fontsize=7,pad=2);idx=np.argmin(abs(tt-t))
        z.text(.5,-.23,f'{yy[idx,c]/(cal if num==5 else 1):+.3f}',ha='center',va='top',transform=z.transAxes,fontsize=7.5)
    a=f.add_subplot(outer[2,0]);b=f.add_subplot(outer[2,1])
    if num==4:
        for i,col,name in [(0,BLUE,'Linear'),(1,RED,'Cosine')]:
            a.plot(vol['x'],vol['heater'][:,i],color=col,label=name)
            b.plot(tt,yy[:,i+2],color=col,label=name)
        a.set(xlabel='Axial position  x/L',ylabel='Heat redistribution');b.set(xlim=(0,2.5),xlabel='Time  t/t₀',ylabel='Mixed outlet  Y')
        for v in [-.15,.15]:b.axhline(v,ls=':',color=GRAY,lw=.8)
        panel(a,'e','Heater distribution');panel(b,'f','Outlet after command reversal');a.legend(fontsize=7);b.legend(fontsize=7)
    else:
        for i,col,ls,name in [(4,RED,'-','C, two'),(5,BLUE,'--','D, two'),(6,TEAL,'-','D, three')]:a.plot(tt,yy[:,i]/cal,c=col,ls=ls,label=name)
        for v in [-1.87,1.87]:a.axhline(v,ls=':',color=GRAY,lw=.8)
        a.set(xlim=(0,26),xlabel='Time  t/t₀',ylabel='Outlet  Y/p');a.legend(loc='lower center',bbox_to_anchor=(.50,1.13),ncol=3,fontsize=7,columnspacing=.7);panel(a,'e','Outlet histories')
        signed=np.load(R/'volume/traces_medium.npz')['coded_step']
        max_two=np.maximum(2*np.sin(.55)*np.ptp(signed,axis=1),2*np.sin(1.1)*np.max(abs(signed),axis=1))/cal
        b.scatter(max_two,[1,0],color=[RED,BLUE]);b.axvline(1.87,ls=':',color=GRAY);b.set(yticks=[0,1],yticklabels=['D','C'],ylim=(-.65,1.65),xlim=(1.72,1.97),xlabel='Two-jump limit  M₂/p');panel(b,'f','Support over all jump times')
    cb(f,f.add_axes([.31,.125,.41,.014]),cm,norm,'Local temperature change  ΔT / ΔTref',[-3.2,-.3,0,.3,3.2])
    save(f,pdf,export or num)
def f6(pdf):
    f=plt.figure(figsize=(8.35,6.45));g=f.add_gridspec(3,6,left=.09,right=.97,top=.93,bottom=.242,hspace=.7,wspace=1.,height_ratios=[1.2,.8,.9]);v=[snapshot(1.05,c)[:,:,2:] for c in (2,3)]
    for i,t in enumerate(v):
        a=f.add_subplot(g[0,i*3:(i+1)*3]);iso_view(a,t);panel(a,'ab'[i],['Linear heater','Cosine heater'][i])
    out=[q[-1] for q in v];x=vol['z'];y=vol['y'][2:]
    for i,(arr,lab) in enumerate(zip([u]+out,['Axial speed','Linear outlet','Cosine outlet'])):
        a=f.add_subplot(g[1,2*i:2*i+2]);im=a.imshow(arr.T,origin='lower',extent=[0,3,0,1],cmap=cm if i else 'cividis',norm=norm if i else Normalize(0,1.82),aspect='equal')
        if i:a.contour(x,y,u.T,levels=[.5,1,1.5],colors=INK,linewidths=.55)
        a.set(xlabel='z/H',ylabel='y/H',yticks=[0,1]);panel(a,'cde'[i],lab)
    a=f.add_subplot(g[2,:3]);b=f.add_subplot(g[2,3:])
    for i,t in enumerate(v):
        a.bar(i-.14,np.mean(t<-.15),.27,color=BLUE,label='ΔT < −0.15' if i==0 else None);a.bar(i+.14,np.mean(t>.15),.27,color=RED,label='ΔT > 0.15' if i==0 else None)
        face=t[-1];xp=[np.mean(u*np.maximum(face,0)),np.mean(u*np.minimum(face,0))]
        b.bar(i-.14,xp[0],.27,color=RED);b.bar(i+.14,xp[1],.27,color=BLUE);b.plot(i,sum(xp),'ko',ms=4,label='Net outlet' if i==0 else None)
    for ax in [a,b]:ax.set(xticks=[0,1],xticklabels=['Linear','Cosine']);ax.legend(fontsize=7)
    a.set(ylabel='Fluid-volume fraction');b.set(ylabel='Outlet contribution');b.axhline(0,lw=.7,color=GRAY)
    panel(a,'f','Warm and cold volumes');panel(b,'g','Velocity-weighted outlet')
    cb(f,f.add_axes([.13,.158,.26,.014]),'cividis',Normalize(0,1.82),'Speed  u/U₀',[0,1,1.82]);cb(f,f.add_axes([.60,.158,.26,.014]),cm,norm,'ΔT / ΔTref',[-3.2,0,3.2])
    save(f,pdf,6)
def f7(pdf,export=None):
    f=plt.figure(figsize=(8.35,6.15));g=f.add_gridspec(3,6,left=.095,right=.97,top=.94,bottom=.245,hspace=.62,wspace=1.05,height_ratios=[.83,.92,1.5])
    for i,r in enumerate((0,4,-4)):
        u0=np.load(L/f'q27_h32_x1_r{r}.npz')['u'];fld=np.load(L/f'field_r{r}.npz')
        a=f.add_subplot(g[0,2*i:2*i+2]);a.imshow(u0[0].T,extent=[0,3,0,1],origin='lower',vmin=0,vmax=2,cmap='cividis')
        if r:a.streamplot((np.arange(96)+.5)/32,(np.arange(32)+.5)/32,u0[2].T,u0[1].T,color='white',density=(.54,.45),arrowsize=.62,linewidth=.55)
        a.set(xlabel='z/H',ylabel='y/H' if not i else '',yticks=[0,1]);panel(a,'abc'[i],f'R = {r:+d}' if r else 'R = 0')
        b=f.add_subplot(g[1,2*i:2*i+2]);cut(b,fld['temperature']);panel(b,'def'[i],f'Y = {float(fld["outlet"]):.3f}')
    a=f.add_subplot(g[2,:3]);b=f.add_subplot(g[2,3:]);p=trace(0)['g'].max()
    for j,r in enumerate((0,4,-4)):
        z=trace(r)['g'];a.plot(np.arange(len(z))*.0125,z,color=COL[r],ls=['-','--','-.'][j],label=f'R = {r:+d}' if r else 'R = 0')
        if r:
            dat=[np.load(L/f'heat_control_{s}_r{r}_fine.npz')['g'].max()/p for s in ('flow_only','axial_only')]+[z.max()/p,trace(r,prefix='constantflow_')['g'].max()/p]
            b.scatter(dat,np.arange(4)+(.085 if r==4 else -.085),color=COL[r],marker='o' if r==4 else 's',s=16)
    a.set(xlim=(0,2.3),xlabel='Time  t/t₀',ylabel='Outlet step  g');a.legend(fontsize=7,loc='upper left')
    b.axvline(1.87/(2*np.sin(1.1)),color=GRAY,ls=':');b.set(yticks=range(4),yticklabels=['Flow loss only','Axial profile','Full field','Flow restored'],xlabel='Peak ratio  p/p₀');b.tick_params(axis='y',labelsize=7)
    panel(a,'g','Thermal response');panel(b,'h','Velocity controls')
    cb(f,f.add_axes([.14,.145,.25,.014]),'cividis',Normalize(0,2),'Axial speed  u/U₀',[0,1,2]);cb(f,f.add_axes([.61,.145,.25,.014]),cm,norm,'ΔT / ΔTref',[-3.2,0,3.2])
    save(f,pdf,export or 7)
def f8(pdf):
    f,axes=plt.subplots(2,2,figsize=(8.35,6.0));f.subplots_adjust(left=.11,right=.97,top=.94,bottom=.18,wspace=.37,hspace=.65);a,b,c,d=axes.ravel()
    for tag,h,m,col in [('medium',24,'o',GRAY),('fine',32,'D',BLUE)]:
        pts=[]
        for fn in L.glob(f'heat_q27_h{h}_x1_r*_{tag}.npz'):
            if '_u0.' in fn.name:continue
            r=float(fn.name.split('_x1_r')[1].split('_')[0]);z=np.load(fn);j=np.argmin(abs(z['delays']-4));pts.append((r,z['edges'][j,1,1]/(1.87*trace(0,tag)['g'].max())))
        x,y=np.array(sorted(pts)).T;a.plot(x,y,'-'+m,color=col,ms=3.3,label=tag.capitalize())
    for k,r in enumerate((0,4,-4)):
        z=trace(r);j=np.argmin(abs(z['delays']-4));base=trace(0)['g'].max()
        b.plot(z['delays'],z['edges'][:,1,1]/(1.87*base),color=COL[r],ls=['-','--','-.'][k],label=(f'{r:+d}' if r else '0'))
        for ic,mark in [(0,'o'),(1,'s')]:
            y=z['edges'][j,ic,1];c.plot([k-.12,k+.12],[y/base,y/max(z['g'])],color=COL[r],lw=.8);c.scatter(k-.12,y/base,marker=mark,c=COL[r],s=22);c.scatter(k+.12,y/max(z['g']),marker=mark,facecolor='white',edgecolor=COL[r],s=22)
        for n in (2,3):
            m=next(v for v in rows(L/'histories.csv') if v['case']==str(r) and v['code']=='D' and v['threshold']=='fixed' and v['events']==str(n))
            d.errorbar(n+.13*(k-1),1e4*float(m['phase_integral']),yerr=1.96e4*float(m['mc_se']),color=COL[r],fmt=['o','s','D'][k],ms=4,capsize=3,label=(f'{r:+d}' if r else '0') if n==3 else None)
    for ax in (a,b):ax.axhline(1,color=GRAY,ls=':',lw=.9);ax.legend(fontsize=7);ax.set_ylabel('D two-jump limit / fixed limit')
    a.set_xlabel('Signed rotation  R');b.set_xlabel('Tap spacing  Δ/t₀')
    c.axhline(1.87,color=GRAY,ls=':');c.set(xticks=range(3),xticklabels=['0','+4','−4'],xlabel='Signed rotation  R',ylabel='Two-jump limit / calibration peak')
    d.set(xticks=[2,3],xlabel='Number of jumps',ylabel='Conditional probability  (×10⁻⁴)',xlim=(1.6,3.4));d.legend(fontsize=7)
    for ax,k,t in zip(axes.ravel(),'abcd',['Fixed specification','Temporal overlap','C (circles) and D (squares)','D at a fixed temperature']):panel(ax,k,t)
    save(f,pdf,8)
def f9(pdf):
    f,axes=plt.subplots(2,2,figsize=(8.35,6.25));f.subplots_adjust(left=.11,right=.97,top=.94,bottom=.19,wspace=.41,hspace=.65);a,b,c,d=axes.ravel()
    dat=rows(F/'parity.csv')
    for eta,col,ls,lab in [(1,RED,'-','Lower wall'),(0,INK,'--','Equal split'),(-1,BLUE,'-.','Upper wall')]:
        z=sorted((float(v['R']),float(v['peak'])) for v in dat if v['grid']=='medium' and v['scheme']=='centered' and float(v['eta'])==eta);x,y=np.array(z).T;a.plot(x,y,ls,color=col,label=lab);a.plot(x,y,'o',ms=2.5,color=col)
    a.set(xlim=(-4.2,4.2),xlabel='Signed rotation  R',ylabel='Two-wall step peak  p/p₀');a.legend(fontsize=7)
    for ax,key in [(b,'even'),(c,'odd')]:
        for sch,mark,col in [('upwind','o',RED),('centered','s',BLUE)]:
            z=sorted((float(v['R']),abs(float(v[key]))) for v in dat if v['grid']=='fine' and v['scheme']==sch and float(v['eta'])==1 and 0<float(v['R'])<=.5)
            x,y=np.array(z).T;ax.loglog(x,y,'-'+mark,ms=3.5,color=col,label=sch.capitalize())
        powers=2 if key=='even' else 1;xx=np.array([.035,.15]);ax.plot(xx,y[0]*.48*(xx/x[0])**powers,':',color=INK,label=f'Slope {powers}');ax.set(xlabel='Rotation magnitude  |R|',ylabel=('Normalized even response  |E|' if key=='even' else 'Normalized odd response  |O|'));ax.legend(fontsize=7)
    for sch,col,mark in [('centered',BLUE,'s'),('upwind',RED,'o')]:
        z=sorted((float(v['R']),float(v[sch+'_D2'])) for v in rows(F/'single_wall.csv') if v['grid']=='fine');x,y=np.array(z).T;d.plot(x,y,'-'+mark,ms=3.3,color=col,label=sch.capitalize())
    d.axhline(1,color=GRAY,ls=':');d.set(xlim=(-2.56,-1.44),ylim=(.97,1.027),xticks=[-2.5,-2,-1.5],xlabel='Signed rotation  R',ylabel='One-wall D two-jump limit / spec.');d.legend(fontsize=7,loc='upper right')
    d.annotate('1.0022',(-2,1.002236),(-1.88,1.0105),fontsize=7,color=RED,arrowprops=dict(arrowstyle='-',lw=.6,color=RED))
    d.annotate('0.9946',(-2,.99459),(-2.36,.983),fontsize=7,color=BLUE,arrowprops=dict(arrowstyle='-',lw=.6,color=BLUE))
    for ax,k,t in zip(axes.ravel(),'abcd',['Redistributing heat between walls','Even component at t/t₀ = 0.65','Odd component at t/t₀ = 0.65','Sensitivity of the threshold crossing']):panel(ax,k,t)
    save(f,pdf,9)
def f10(pdf):
    f,axes=plt.subplots(1,2,figsize=(8.35,4.15))
    f.subplots_adjust(left=.105,right=.966,top=.89,bottom=.315,wspace=.4)
    for label,ls in [('medium','--'),('fine','-')]:
        for scheme,col,mark in [('centered',BLUE,'s'),('upwind',RED,'o')]:
            data=sorted([r for r in rows(F/'time'/f'{label}_{scheme}.csv') if float(r['R'])==-2],key=lambda q:float(q['dt']))
            x=np.array([float(r['dt']) for r in data])
            for ax,key in zip(axes,['D2_over_mesh_spec','D2_over_common_spec']):
                y=[float(r[key]) for r in data]
                ax.plot(x,y,linestyle=ls,marker=mark,ms=4.2,markerfacecolor=col if label=='fine' else 'white',color=col,label=f'{label.capitalize()}, {scheme}')
    for a in axes:
        a.axhline(1,color=INK,ls=':',lw=.9)
        a.set_xscale('log',base=2);a.set_xticks([.003125,.00625,.0125,.025],labels=['1/320','1/160','1/80','1/40']);a.tick_params(axis='x',pad=3)
        a.set_xlabel('Time step  Δt/t₀');a.set_ylabel('Two-jump limit / temperature specification')
    axes[0].legend(fontsize=7,loc='lower left')
    panel(axes[0],'a','Nonrotating calibration on each mesh and time step')
    panel(axes[1],'b','A single absolute temperature on every calculation')
    save(f,pdf,10)
def make(pdf):
    style();f45(pdf,4);f45(pdf,5);f6(pdf);f7(pdf);f8(pdf);f9(pdf);f10(pdf)
