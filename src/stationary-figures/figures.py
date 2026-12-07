"""All manuscript panels. Run in the unpacked Supplemental Material archive."""
import csv
import os
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, AsinhNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
from field_plates import cm,cut
from paper_style import style
root=Path(__file__).resolve().parents[1]; sim=root/'science'
base=Path(os.environ.get('THERMAL_BASE_DATA',root/'base'))
out=Path(os.environ.get('THERMAL_FIGURES',root/'figures'));out.mkdir(exist_ok=True,parents=True)
style()
plt.rcParams.update({'font.size':9.2,'axes.labelsize':9.2,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,'lines.linewidth':1.5,'savefig.dpi':400,'axes.linewidth':.6,'font.family':'DejaVu Sans'})
blue='#194E80'; orange='#A44221'; teal='#177268'; gray='#51565a'; black='#252525'
def panel(a,k):
    a.text(-.13,1.02,'('+k+')',fontweight='bold',transform=a.transAxes,ha='left',va='bottom',fontsize=10)
def export(f,name):
    f.savefig(out/(name+'.pdf'),dpi=400)
    plt.close(f)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def history(aa,ss):
    tag='' if (aa,ss)==(-1,-1) else f'_flow{aa}_{ss}'
    name='192x144x72_wall8_ax2_cross1_sub2_end1.25_direct0'+tag+'.npz'
    with np.load(sim/'histories'/name) as d:return d['time'],d['g']
def protocol():
    fig=plt.figure(figsize=(7.02,3.62))
    a=fig.add_axes([.080,.59,.38,.30]);b=fig.add_axes([.58,.59,.395,.30])
    c=fig.add_axes([.095,.14,.37,.29]);e=fig.add_axes([.61,.14,.365,.29])
    a.set(xlim=(-.07,1.08),ylim=(-.4,1.1));a.axis('off');panel(a,'a')
    a.add_patch(Rectangle((0,.12),1,.55,ec=black,fc='#eef4f6',lw=.7))
    a.add_patch(Rectangle((0,-.02),1,.14,ec=black,fc='#cfbba7',lw=.7))
    a.annotate('',(.11,.67),(.11,.12),arrowprops=dict(arrowstyle='<->',lw=.7))
    a.text(.145,.38,r'$H$',va='center')
    a.annotate('Flow',(.80,.40),(.29,.40),va='center',arrowprops=dict(arrowstyle='->',lw=1.1))
    a.text(.5,.80,r'$L=50H,\ W=3H$',ha='center');a.text(.0,-.25,'Heated wall');a.text(1.,-.25,'Outlet',ha='right')
    x=np.linspace(0,1)
    b.axhline(0,color=gray,lw=.6);b.plot(x,np.sqrt(3)*(2*x-1),color=blue,label='Full length')
    for j,(left,right) in enumerate([(0,.5),(.5,1)]):
        xx=np.linspace(left,right);yy=np.sqrt(6)*(2*(xx-left)/(right-left)-1)*[1,-1][j]/np.sqrt(2)
        b.plot(xx,yy,'--',color=orange,label='Opposed halves' if j==0 else None)
    b.set(xlim=(0,1),xticks=[0,.5,1],yticks=[-1,0,1],xlabel=r'$x/L$',ylabel='Flux profile')
    b.legend(loc='lower center',bbox_to_anchor=(.48,1.0),ncol=2,handlelength=1.1,columnspacing=.55,handletextpad=.3);panel(b,'b')
    t,g=history(-1,-1);c.plot(t,g,color=blue);c.set(xlim=(0,1.25),ylim=(0,.45),xlabel=r'$t/t_0$',ylabel=r'Step response $g$');panel(c,'c')
    starts=np.array([0,4,8,12,16.35]);co=np.array([-2,5,-4,6,-4])/6
    for times,v,color,m,label in [(starts,co,blue,'o',r'Forward $c_j$'),(starts+12.35,-co,orange,'x',r'Return $-c_j$')]:
        e.vlines(times,0,v,lw=1.15,color=color);e.plot(times,v,m,color=color,label=label,ms=4.6)
    e.axhline(0,color=gray,lw=.6);e.set(xlim=(-1,30),ylim=(-1.2,1.1),xlabel=r'Start time / $t_0$',ylabel='Step weight',yticks=[-1,0,1])
    e.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=2,handlelength=1.1,columnspacing=.5);panel(e,'d')
    export(fig,'protocol')
def rotation():
    fig=plt.figure(figsize=(7.02,4.50))
    ax=[fig.add_axes(box) for box in [[.071,.64,.392,.25],[.555,.64,.392,.25],[.099,.172,.35,.275],[.594,.172,.36,.275]]]
    speed_colors = LinearSegmentedColormap.from_list(
        "axial_speed", ["#f4f8fc", "#d6e9f8", "#a6cfee", "#72a8d2"]
    )
    speed_scale = Normalize(vmin=0, vmax=1.8)
    for a,sign,name,k in zip(ax[:2],[-1,1],['velocity','positive_velocity'],'ab'):
        u,v,w=np.load(sim/(name+'.npz'))['u'];ny=u.shape[1];nz=u.shape[0]
        zz=(np.arange(nz)+.5)*3/nz; yy=(np.arange(ny)+.5)/ny
        im = a.imshow(u.T, origin="lower", extent=(0, 3, 0, 1), aspect="equal",
                      cmap=speed_colors, norm=speed_scale)
        # Unscaled direction with uniform physical coordinate units.
        a.streamplot(zz,yy,w.T,v.T,color='#16334d',density=(.85,.6),linewidth=.7,arrowsize=.80)
        a.plot([0,3],[-.02,-.02],color=orange,lw=2,clip_on=False)
        a.set(xlim=(0,3),ylim=(0,1),xticks=[0,1,2,3],yticks=[0,1],xlabel=r'$z/H$',ylabel=r'$y/H$')
        a.set_title(r'$R='+str(sign*4)+'$',fontsize=10);panel(a,k)
    cb=fig.colorbar(im,cax=fig.add_axes([.35,.535,.31,.015]),orientation='horizontal',ticks=[0, .6, 1.2, 1.8])
    cb.ax.tick_params(labelsize=9,pad=1,length=2);cb.ax.set_title(r'$u/U_0$',fontsize=9,pad=3)
    for a,sign,k in zip(ax[2:],[-1,1],'cd'):
        for secondary,col,ls,lab in [(-1,blue,'-',r'$R_\perp=-4$'),(1,orange,'--',r'$R_\perp=+4$'),(0,gray,':',r'$(v,w)=0$')]:
            t,y=history(sign,secondary);a.plot(t,y,color=col,ls=ls,label=lab)
            i=np.argmax(y);a.plot(t[i],y[i],'o',mfc='white',mec=col,ms=4)
        a.axhline(.39916776,color=gray,lw=.65,ls=(0,(4,3)))
        a.set(xlim=(.38,.83),ylim=(.315,.413),xlabel=r'$t/t_0$',ylabel=r'$g(t)$',yticks=[.32,.36,.40])
        a.set_title(r'Axial velocity from $R='+str(sign*4)+'$',fontsize=9.3,pad=4);panel(a,k)
    fig.legend(*ax[3].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,columnspacing=1.4,handlelength=1.8)
    export(fig,'rotation')
def fields():
    fig=plt.figure(figsize=(7.02,4.88))
    # Each side shows half the wall-normal layers in an exterior edge, reduced only for display.
    boxes=[(.035,.66,.43,.265),(.525,.66,.43,.265),(.09,.468,.34,.16),(.58,.468,.34,.16)]
    ax=[fig.add_axes(b) for b in boxes]
    files=[np.load(sim/'fields'/f'R{s}.npz') for s in [-4,4]]
    maxv=max(np.max(np.abs(d['half_field'])) for d in files)
    lim=1.10
    norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=.50)
    for j,(d,sign) in enumerate(zip(files,[-4,4])):
        h=d['half_field']; ns=int(d['ns']); nz,ny,nx=h.shape
        f=np.concatenate([h,h[::-1]],axis=0).transpose(2,0,1)
        wall=f[:,:,:ns].reshape(nx,2*nz,2,ns//2).mean(-1)
        fluid=f[:,:,ns:]; field=np.concatenate([wall,fluid],axis=-1)
        cut(ax[j],field,norm)
        ax[j].text(.0,1.03,'('+chr(97+j)+')',transform=ax[j].transAxes,weight='bold',fontsize=10)
        ax[j].text(.5,1.02,r'$R='+str(sign)+r',\quad t/t_0='+f'{float(d["time"]):.3f}'+'$',transform=ax[j].transAxes,ha='center',fontsize=10)
        face=d['outlet_face'][:,ns:]; full=np.concatenate([face,face[::-1]]).T
        z=(np.arange(2*nz)+.5)*3/(2*nz);y=(np.arange(ny-ns)+.5)/(ny-ns)
        a=ax[2+j];a.imshow(full,cmap=cm,norm=norm,extent=(0,3,0,1),origin='lower',aspect='equal')
        a.contour(z,y,full,levels=[-.6259196744110879],colors='white',linewidths=1.)
        a.set(xticks=[0,1,2,3],yticks=[0,1],xlabel=r'$z/H$',ylabel=r'$y/H$');panel(a,chr(99+j))
        a.texts[-1].set_position((-.13,.87))
    cax=fig.add_axes([.32,.68,.36,.015])
    cbar=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=cax,orientation='horizontal',ticks=[-1,-.5,0,.4])
    cbar.ax.tick_params(labelsize=9,pad=1,length=2);cbar.ax.set_title(r"$T^{\prime}/\Delta T_0$",fontsize=9,pad=3)
    a=fig.add_axes([.115,.11,.335,.218]);b=fig.add_axes([.62,.11,.33,.218])
    for name,color,ls,lab in [('','-','-',r'$R=-4$'),('_flow1_1','x','--',r'$R=+4$')]:
        path=sim/'histories'/('192x144x72_wall8_ax2_cross1_sub2_end17.5_direct1'+name+'.npz')
        with np.load(path) as f:
            a.plot(f['time'],-f['g'],color=blue if name=='' else orange,ls=ls,label=lab)
    a.axhline(.6259196744,color=gray,lw=.8,ls=':');a.set(xlim=(16.77,17.14),ylim=(.594,.638),xlabel=r'$t/t_0$',ylabel=r'$-Y$',yticks=[.60,.62,.635])
    a.legend(loc='lower center',fontsize=9,handlelength=1.4,ncol=2,columnspacing=.55);panel(a,'e')
    results=rows(sim/'tables/weight_sweep.csv')
    r=np.geomspace(1,16,200);b.plot(r,(1+r)/np.sqrt(r),color=gray,lw=1.)
    for val,col,marker in [(.001,blue,'o'),(.004,orange,'x')]:
        r=[x for x in results if float(x['relative_margin'])==val]
        b.plot([float(x['r']) for x in r],[float(x['ratio']) for x in r],marker,mfc='none',mec=col,color=col,ms=5)
    b.set(xscale='log',xlim=(.91,18),ylim=(1.88,4.52),xlabel=r'Weight ratio $a/b$',ylabel=r'$\Delta\ell/\Delta t$',yticks=[2,3,4])
    b.set_xticks([1,2,4,9,16],labels=['1','2','4','9','16']);b.minorticks_off();panel(b,'f')
    export(fig,'fields')
def intervention():
    fig=plt.figure(figsize=(7.02,4.24))
    ax=[fig.add_axes(b) for b in [(.03,.615,.435,.29),(.53,.615,.435,.29),(.115,.175,.36,.255),(.625,.175,.34,.255)]]
    with np.load(base/'correction/direct_volume.npz') as f:
        t=f['time'];y=f['measured'];fields=f['field_at_peak'];mark=int(f['mark'])
    diff=fields[:,:,:,1:]-fields[:,:,:,0,None]
    lim=np.ceil(abs(diff).max()*10)/10;norm=AsinhNorm(linear_width=lim/20,vmin=-lim,vmax=lim)
    for j,lab in enumerate(['Upstream pulse','Downstream pulse']):
        a=ax[j];cut(a,diff[:,:,:,j],norm);a.text(0,1.0,'('+chr(97+j)+')',transform=a.transAxes,fontsize=10,weight='bold')
        a.text(.52,1.01,lab,transform=a.transAxes,ha='center',fontsize=10)
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.31,.56,.38,.018]),orientation='horizontal')
    cb.set_ticks([-lim,-lim/5,0,lim/5,lim],labels=[f'{x:g}' for x in [-lim,-lim/5,0,lim/5,lim]])
    cb.ax.minorticks_off();cb.ax.tick_params(pad=1,length=2)
    cb.ax.set_title(r"Temperature change / $\Delta T_0$",fontsize=9,pad=4)
    a,b=ax[2:];a.axvspan(.675,1.075,color='#eeeeee');a.axvline(t[mark],color=gray,lw=.7,ls=':')
    for j,(name,col,ls) in enumerate([('Baseline',black,'-'),('Upstream',orange,'--'),('Downstream',blue,'-.')]):
        a.plot(t,y[:,j],color=col,ls=ls,label=name)
    a.axhline(.23,color=gray,ls=':',lw=1);a.set(xlim=(0,2.5),xlabel=r'$t/t_0$',ylabel=r'$Y$');panel(a,'c')
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,.005),handlelength=2,columnspacing=1.)
    rr=[r for r in rows(base/'correction/timing.csv') if r['group']=='initial' and float(r['R'])==4 and float(r['c'])==.6]
    for tag,col,ls in [('off',black,'-'),('up',orange,'--'),('down',blue,'-.')]:
        sub=[r for r in rr if r['method']==('up' if tag=='off' else tag)]
        b.plot([float(r['gap']) for r in sub],[float(r['off' if tag=='off' else 'best']) for r in sub],ls=ls,color=col)
    b.axhline(.23,color=gray,ls=':',lw=.9);b.set(xlim=(0,2),xlabel=r'$\ell/t_0$',ylabel='Peak magnitude');panel(b,'d')
    export(fig,'correction')
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['protocol','rotation','fields','intervention']:
        globals()[name]()
