from pathlib import Path
import csv,json,numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from field_plates import cut,heading,label,output,cm,norm,INK,GRAY
R=Path(__file__).parent/'results/lbm'
COLOR={0:'#263c51',4:'#a94325',-4:'#007c78'}
def thermal(r,h=32,tag='fine',pre=''):
    return np.load(R/f'heat_{pre}q27_h{h}_x1_r{r:g}_{tag}.npz')
def add(pdf):
    fig=plt.figure(figsize=(11.3,8.45))
    heading(fig,7,'Rotation changes heat transport from one heated wall',
      'Rectangular duct, fixed pressure gradient. The commanded heater step, thermal scales and time are common to every column.')
    for i,r in enumerate((0,4,-4)):
        left=.065+i*.31;u=np.load(R/f'q27_h32_x1_r{r}.npz')['u'];field=np.load(R/f'field_r{r}.npz')
        label(fig,left,.805,'No rotation' if not r else ('Positive rotation' if r>0 else 'Negative rotation'),11,INK,'bold');label(fig,left,.777,f'R = {r:+d}     |     bulk speed = {u[0].mean():.3f} Uref',8,GRAY)
        ax=fig.add_axes([left,.64,.265,.115]);im=ax.imshow(u[0].T,extent=[0,3,0,1],origin='lower',vmin=0,vmax=2,cmap='cividis',aspect='equal')
        z=(np.arange(u.shape[1])+.5)/32;y=(np.arange(32)+.5)/32
        if r:
            ax.streamplot(z,y,u[2].T,u[1].T,density=(.6,.53),color='white',linewidth=.68,arrowsize=.66)
        ax.set(xlabel='Span  z / H',ylabel='y / H' if not i else '',xticks=[0,1.5,3],yticks=[0,1]);ax.tick_params(labelsize=7,pad=1)
        ax=fig.add_axes([left-.012,.398,.29,.145]);cut(ax,field['temperature'])
        label(fig,left,.388,f'Mixed outlet at t = 0.65:  {float(field["outlet"]):.3f}',8,INK)
    label(fig,.065,.56,'a   Axial speed (color) and cross-sectional streamlines (white)',9,INK,'bold')
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,2),cmap='cividis'),cax=fig.add_axes([.65,.56,.24,.009]),orientation='horizontal',ticks=[0,1,2]);cb.ax.tick_params(labelsize=7)
    label(fig,.065,.335,'b   Fluid and solid temperature at the same instant',9,INK,'bold')
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.59,.335,.3,.009]),orientation='horizontal');cb.set_ticks([-3.2,-.3,0,.3,3.2],labels=['−3.2','−0.3','0','0.3','3.2']);cb.ax.tick_params(labelsize=7)
    ax=fig.add_axes([.11,.10,.39,.166])
    for r in (0,4,-4):
        a=thermal(r);t=np.arange(len(a['g']))*.0125;ax.plot(t,a['g'],color=COLOR[r],label=f'R = {r:+d}')
    ax.set(xlim=(0,2.4),ylim=(0,.40),xlabel='Time  t / (L / Uref)',ylabel='Mixed outlet');ax.legend(frameon=False,fontsize=7,ncol=3,loc='lower right')
    ax=fig.add_axes([.615,.105,.29,.16]);base=thermal(0)['g'].max()
    sets=[np.array([np.load(R/f'heat_control_{key}_r{r}_fine.npz')['g'].max()/base for r in (4,-4)]) for key in ('flow_only','axial_only')]
    sets+=[[thermal(r)['g'].max()/base for r in (4,-4)],[thermal(r,pre='constantflow_')['g'].max()/base for r in (4,-4)]]
    for i,k in enumerate(sets):
        ax.plot(k,[3-i+.09,3-i-.09],color='#9babad',lw=1)
        for j,r in enumerate((4,-4)):ax.scatter(k[j],3-i+(.09 if j==0 else -.09),c=COLOR[r],s=18,zorder=3)
    ax.axvline(1.87/(2*np.sin(1.1)),color=GRAY,ls=':',lw=1);ax.set(yticks=range(4),yticklabels=['Flow restored','Full field','Axial only','Flow loss only'],xlim=(1.025,1.14),ylim=(-.5,3.5),xlabel='Peak / nonrotating peak');ax.tick_params(labelsize=7)
    label(fig,.065,.285,'c   Resolved thermal step response',9,INK,'bold');label(fig,.54,.285,'d   Which velocity change raises the peak?',9,INK,'bold')
    label(fig,.065,.027,'Velocity: D3Q27, 96 × 32 cross section. Temperature: 64 × 32 × 16 fluid cells plus two solid layers. The heated plate lies at y = 0.',8,GRAY)
    output(fig,pdf,7)
    fig=plt.figure(figsize=(11.3,8.45))
    heading(fig,8,'A fixed temperature limit can change the event count',
       'C and D use the same thermal step response, with five delayed copies separated by four reference residence times.')
    a=fig.add_axes([.105,.55,.36,.22]);b=fig.add_axes([.595,.55,.34,.22])
    for tag,h,mark,col in [('medium',24,'o','#8ba7ac'),('fine',32,'D','#135c64')]:
        pairs=[]
        for f in R.glob(f'heat_q27_h{h}_x1_r*_{tag}.npz'):
            val=f.name.split('_x1_r')[1].split('_')[0]
            if '_u0.' in f.name:continue
            rr=float(val);n=np.load(f);j=np.argmin(abs(n['delays']-4));pairs.append((rr,n['edges'][j,1,1]/(1.87*thermal(0,h,tag)['g'].max())))
        x,y=np.array(sorted(pairs)).T;a.plot(x,y,'-'+mark,ms=3.5,color=col,label=tag.capitalize())
    a.axhline(1,color=GRAY,ls='--');a.set(xlabel='Signed rotation  R',ylabel='D two-event limit / fixed threshold',ylim=(.93,1.15));a.legend(frameon=False,fontsize=8)
    for r in (0,4,-4):
        n=thermal(r);j=n['delays'];b.plot(j,n['edges'][:,1,1]/(1.87*thermal(0)['g'].max()),color=COLOR[r],label=f'R = {r:+d}')
    b.axhline(1,color=GRAY,ls='--');b.set(xlim=(0,4.05),ylim=(.05,1.15),xlabel='Tap spacing / reference residence time',ylabel='D two-event limit / fixed threshold');b.legend(frameon=False,fontsize=7,ncol=1,loc='lower right')
    label(fig,.065,.799,'a   Changing rotation at fixed tap spacing',10,INK,'bold');label(fig,.55,.799,'b   Changing tap spacing at fixed rotation',10,INK,'bold')
    a=fig.add_axes([.105,.17,.36,.215]);b=fig.add_axes([.595,.17,.34,.215])
    for code,ic,marker in [('C',0,'o'),('D',1,'s')]:
        for k,r in enumerate((0,4,-4)):
            n=thermal(r);j=np.argmin(abs(n['delays']-4));y=n['edges'][j,ic,1]
            a.plot([k-.11,k+.11],[y/thermal(0)['g'].max(),y/n['g'].max()],color=COLOR[r],lw=1)
            a.scatter(k-.11,y/thermal(0)['g'].max(),marker=marker,s=35,color=COLOR[r]);a.scatter(k+.11,y/n['g'].max(),marker=marker,s=35,edgecolor=COLOR[r],facecolor='white')
    a.axhline(1.87,color=GRAY,ls='--');a.set(xticks=range(3),xticklabels=['0','+4','−4'],ylabel='Two-event limit / calibration peak',xlabel='Signed rotation  R',ylim=(1.72,2.22))
    data=list(csv.DictReader((R/'histories.csv').open()))
    for r in (0,4,-4):
        for i,n in enumerate((2,3)):
            row=next(x for x in data if x['case']==str(r) and x['code']=='D' and x['threshold']=='fixed' and x['events']==str(n))
            x=i+{0:-.16,4:0,-4:.16}[r];v=float(row['phase_integral'])*1e4;e=1.96*float(row['mc_se'])*1e4
            b.errorbar([x],[v],yerr=[e],marker='o',ms=4,capsize=3,color=COLOR[r],label=f'R = {r:+d}' if i==1 else None)
    b.set(xticks=[0,1],xticklabels=['Two events','Three events'],ylabel='Conditional probability  (×10⁻⁴)',ylim=(-.2,4.2),xlim=(-.4,1.4));b.legend(frameon=False,fontsize=7,loc='upper left')
    label(fig,.065,.425,'c   Fixed (filled) and recalibrated (open) thresholds',9,INK,'bold');label(fig,.55,.425,'d   Independently sampled histories for D',9,INK,'bold')
    label(fig,.065,.069,'c: Circles = C, squares = D. Points above the dashed line can exceed the threshold with two jumps. All one-event limits are below it.',8,GRAY)
    label(fig,.065,.045,'d: 8,388,608 histories per event count in a 26-time-unit window. Bars are 1.96 Monte Carlo standard errors after analytical phase integration.',8,GRAY)
    output(fig,pdf,8)
