from paths import ROOT, save, BLUE, VERMILION
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
base = ROOT / 'revision68/build/original'
sys.path.insert(0,str(base/'plot'))
from paper_style import style
style()
blue=BLUE; orange=VERMILION; gray='#51565a'; black='#252525'
def panel(ax, letter):
    ax.text(-.13,1.02,'('+letter+')',fontweight='bold',transform=ax.transAxes,ha='left',va='bottom',fontsize=10)
def history():
    with np.load(base/'science/histories/192x144x72_wall8_ax2_cross1_sub2_end1.25_direct0.npz') as data:
        return data['time'], data['g']
def protocol():
    fig=plt.figure(figsize=(7.3,3.45),layout='constrained')
    gs=fig.add_gridspec(2,2,width_ratios=[1,1.05])
    a=fig.add_subplot(gs[0,0]); b=fig.add_subplot(gs[1,0]); c=fig.add_subplot(gs[:,1])
    a.set(xlim=(-.07,1.08),ylim=(-.4,1.1));a.axis('off');panel(a,'a')
    a.add_patch(Rectangle((0,.12),1,.55,ec=black,fc='#E4EFF9',lw=.7))
    a.add_patch(Rectangle((0,-.02),1,.14,ec=black,fc='#F4C2A8',lw=.7))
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
    b.legend(loc='upper center',bbox_to_anchor=(.53,1.38),ncol=2,handlelength=1.1,columnspacing=.55,handletextpad=.3);panel(b,'b')
    t,g=history();c.plot(t,g,color=blue);c.set(xlim=(0,1.25),ylim=(0,.45),xlabel=r'$t/t_0$',ylabel=r'Step response $g$');panel(c,'c')
    save(fig,'Figure_1.pdf')
    plt.close(fig)
    fig,e=plt.subplots(figsize=(5.3,1.75),layout='constrained')
    starts=np.array([0,4,8,12,16.35]);co=np.array([-2,5,-4,6,-4])/6
    for times,v,color,m,label in [(starts,co,blue,'o',r'Forward $c_j$'),(starts+12.35,-co,orange,'x',r'Return $-c_j$')]:
        e.vlines(times,0,v,lw=1.15,color=color);e.plot(times,v,m,color=color,label=label,ms=4.6)
    e.axhline(0,color=gray,lw=.6);e.set(xlim=(-1,30),ylim=(-1.2,1.1),xlabel=r'Start time / $t_0$',ylabel='Step weight',yticks=[-1,0,1])
    e.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=2,handlelength=1.1,columnspacing=.5)
    save(fig,'Diagnostic_switches.pdf')
    plt.close(fig)

protocol()
