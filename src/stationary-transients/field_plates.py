"""Render 3-D cutaways and transverse outlet fields from actual solver cells."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, AsinhNorm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import NullLocator

D=Path(__file__).resolve().parent
R=D/'results/volume'; O=D/'release';O.mkdir(exist_ok=True)
INK='#193447';GRAY='#536d79';RED='#a74423';BLUE='#326e99';GREEN='#216e5e'
cm=LinearSegmentedColormap.from_list('thermal',['#1c3269','#3378ad','#93c8d8','#faf9f2','#efbc82','#ce683b','#912b2d'])
norm=AsinhNorm(linear_width=.20,vmin=-3.2,vmax=3.2)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#a1afb3','axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42})
vol=np.load(R/'fields_medium.npz');time=vol['time'];field=vol['temperature'];u=vol['velocity'];cases=list(vol['cases'])
tr=np.load(R/'traces_medium.npz');tt=tr['time'];yy=tr['outlet'];cal=yy[:,0].max()
def snapshot(t,c):
    j=np.argmin(abs(time-t)); assert abs(time[j]-t)<1e-9;return field[j,:,:,:,c]
def proj(x,z,y):
    return np.stack(np.broadcast_arrays(6.3*x-.94*z,.47*x+.65*z+.99*y),axis=-1)
def mesh(ax,xyz,values,color_norm=norm):
    points=proj(*xyz)
    pp=np.stack((points[:-1,:-1],points[1:,:-1],points[1:,1:],points[:-1,1:]),axis=2)
    ax.add_collection(PolyCollection(pp.reshape(-1,4,2),facecolors=cm(color_norm(values.ravel())),edgecolors='face',linewidths=.09,rasterized=True,antialiased=False))
def line(ax,a,b,**kw):
    p=proj(*np.array([a,b]).T);ax.plot(p[:,0],p[:,1],**kw)
def wire(ax):
    s={'color':'#547381','linewidth':.55,'alpha':.7}
    for z in [0,1]:
        for h in [0,1]:
            line(ax,(0,z,h),(1,z,h),**s)
    for x in [0,1]:
        for h in [0,1]:line(ax,(x,0,h),(x,1,h),**s)
        for z in [0,1]:line(ax,(x,z,0),(x,z,1),**s)
def cut(ax,values,color_norm=norm):
    nx,nz,ny2=values.shape;ny=ny2-2
    X=np.linspace(0,1,nx+1); Z=np.linspace(0,1,nz+1); H=np.linspace(0,1,ny+1)
    ax.set(xlim=(-1.05,6.45),ylim=(-.29,2.19),aspect='equal');ax.set_axis_off()
    wire(ax)
    # Far half of the top solid layer and longitudinal midspan plane; near half is cut into three transverse planes.
    xx,zz=np.meshgrid(X,Z,indexing='ij')
    mesh(ax,(xx,zz,np.zeros_like(xx)),values[:,:,1],color_norm)
    xp,hh=np.meshgrid(X,H,indexing='ij')
    mesh(ax,(xp,np.full_like(xp,.5),hh),(values[:,nz//2-1,2:]+values[:,nz//2,2:])/2,color_norm)
    for target in [1/3,2/3,1]:
        j=min(nx-1,round(target*nx)-1);end=(j+1)/nx
        zz,hh=np.meshgrid(Z[:nz//2+1],H,indexing='ij')
        mesh(ax,(np.full_like(zz,end),zz,hh),values[j,:nz//2,2:],color_norm)
        for a,b in [((end,0,0),(end,0,1)),((end,0,1),(end,.5,1)),((end,.5,1),(end,.5,0))]:
            line(ax,a,b,color='#36545f',alpha=.68,linewidth=.47)
    # The visible front edge of the conducting base displays both solid layers.
    xx,hh=np.meshgrid(X,np.array([-.2,-.1,0]),indexing='ij')
    mesh(ax,(xx,np.zeros_like(xx),hh),values[:,0,:2],color_norm)
    for z in [0,.5]:
        line(ax,(0,z,0),(1,z,0),color='#425d66',alpha=.6,linewidth=.5)
def label(fig,x,y,text,size=9,color=INK,weight='normal'):
    fig.text(x,y,text,fontsize=size,color=color,weight=weight)
def heading(fig,k,title,sub):
    label(fig,.055,.956,f'HEAT TRANSPORT   /   FIGURE {k}',9,GREEN,'bold')
    label(fig,.055,.903,title,20,INK,'bold')
    label(fig,.055,.865,sub,9.2,GRAY)
def fieldbar(fig):
    ax=fig.add_axes([.105,.270,.79,.014]); cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=ax,orientation='horizontal')
    ticks=[-3.2,-1,-.3,0,.3,1,3.2];cb.set_ticks(ticks,labels=['−3.2','−1','−0.3','0','+0.3','+1','+3.2'])
    cb.ax.xaxis.set_minor_locator(NullLocator());cb.ax.tick_params(length=2,pad=2,labelsize=7)
    label(fig,.105,.240,'Colder',7.5,BLUE);label(fig,.817,.240,'Warmer',7.5,RED)
    label(fig,.37,.238,'Local temperature change  /  steady reference rise',8,GRAY)
def tile(fig,pos,c,t,title,sub,scale=1):
    xx,top=pos
    label(fig,xx,top,title,10,INK,'bold');label(fig,xx,top-.024,sub,8.1,GRAY)
    ins=fig.add_axes([xx-.004,top-.173,.352,.145]);a=snapshot(t,c);cut(ins,a)
    out=fig.add_axes([xx+.365,top-.136,.077,.057]);out.imshow(a[-1,:,2:].T,origin='lower',cmap=cm,norm=norm,extent=[0,3,0,1],aspect='equal',interpolation='nearest')
    for sp in out.spines.values():sp.set_visible(True);sp.set_linewidth(.5)
    out.set(xticks=[],yticks=[]);label(fig,xx+.366,top-.073,'Outlet face',7.1,GRAY)
    val=yy[np.argmin(abs(tt-t)),c]/scale
    label(fig,xx+.358,top-.149,f'Y = {val:+.3f}',8.2,INK,'bold')
def line_styles(ax):
    ax.grid(axis='y',alpha=.18);ax.tick_params(length=2)
def output(fig,pdf,num):
    fig.savefig(O/f'Thermal_Field_Fig{num}.png',dpi=165,facecolor='white')
    pdf.savefig(fig);plt.close(fig)
def make(book=None):
    from contextlib import nullcontext
    with (nullcontext(book) if book is not None else PdfPages(O/'Thermal_Field_Plates.pdf',metadata={'Title':'Temperature excursions in a conjugate rectangular duct'})) as pdf:
        fig=plt.figure(figsize=(11.3,8.45));heading(fig,4,'Where the outlet temperature changes sign',
          'Same inlet, flow and heater RMS. A heat-source jump at t = 0 is reversed at t = 0.75. Fields are relative to the pre-command state.')
        label(fig,.055,.816,'a   Direct 3-D temperature fields',10.3,INK,'bold'); label(fig,.56,.816,'Flow: inlet at left → outlet at right',8.6,GRAY)
        tile(fig,(.055,.770),2,.3,'Linear heater gradient, t = 0.30','Before the return')
        tile(fig,(.541,.770),3,.3,'Corrected cosine heater, t = 0.30','Before the return')
        tile(fig,(.055,.553),2,1.05,'Linear heater gradient, t = 1.05','After the return')
        tile(fig,(.541,.553),3,1.05,'Corrected cosine heater, t = 1.05','After the return')
        label(fig,.065,.329,'Cuts at x/L = 1/3, 2/3 and 1 expose half-sections. The longitudinal cut is at midspan. The plate is 0.20 H thick.',8.1,GRAY)
        label(fig,.065,.303,'Physical geometry L:H:W = 50:1:3. The axial dimension is compressed. All panels share the signed, asinh-spaced color scale.',8.1,GRAY)
        fieldbar(fig)
        ax=fig.add_axes([.082,.066,.37,.108]);x=vol['x']
        ax.plot(x,vol['heater'][:,0],c=BLUE,lw=1.8,label='Linear');ax.plot(x,vol['heater'][:,1],c=RED,lw=1.8,label='Corrected cosine')
        ax.axhline(0,lw=.6,color=GRAY);ax.set(xlim=(0,1),xlabel='Axial position x/L',ylabel='Heat flux shape');line_styles(ax)
        ax.legend(loc='lower left',fontsize=7,ncol=2,frameon=False);label(fig,.082,.195,'b   Applied heating distribution',9,INK,'bold')
        ax=fig.add_axes([.570,.066,.37,.108])
        for c,col in [(2,BLUE),(3,RED)]:ax.plot(tt,yy[:,c],lw=1.7,c=col)
        for h in [-.15,.15]:ax.axhline(h,lw=.8,ls='--',color=GRAY)
        for v in [.3,1.05]:ax.scatter([v,v],yy[np.argmin(abs(tt-v)),[2,3]],c=[BLUE,RED],s=15,zorder=3)
        ax.axvline(.75,lw=.7,ls=':',c=INK);ax.set(xlim=(0,2.5),xlabel='Time / residence time',ylabel='Bulk outlet Y');line_styles(ax)
        label(fig,.570,.195,'c   Outlet trace and thresholds ±0.15',9,INK,'bold');output(fig,pdf,4)

        fig=plt.figure(figsize=(11.3,8.45));heading(fig,5,'Two jumps cross the threshold for C; D requires three',
           'One 3-D duct and one spatial heater. C and D apply different five-tap time sequences, with equal transfer power at every frequency.')
        label(fig,.055,.814,'a   Fields for two opposite jumps at t = 0 and 4',10.1,INK,'bold')
        tile(fig,(.055,.770),4,8.65,'C, two jumps, t = 8.65','Peak of C during the return experiment',cal)
        tile(fig,(.541,.770),5,8.65,'D, two jumps, t = 8.65','Same clock time and source history',cal)
        label(fig,.055,.584,'b   D with and without a third jump at t = 8',10.1,INK,'bold')
        tile(fig,(.055,.543),5,12.65,'D, two jumps, t = 12.65','Close to its largest absolute two-jump return',cal)
        tile(fig,(.541,.543),6,12.65,'D, three jumps, t = 12.65','A third jump reinforces the outlet excursion',cal)
        label(fig,.065,.329,'Numbers at right show the velocity-weighted outlet change divided by the calibration peak, 0.31929. The decision uses |Y| > 1.87 in those units.',8.05,GRAY)
        label(fig,.065,.303,'Field colors retain the reference-temperature units of Figure 4. Each inset gives the complete outlet face; the 3-D cutaway exposes the interior.',8.05,GRAY)
        fieldbar(fig)
        ax=fig.add_axes([.086,.065,.55,.11])
        for idx,co,lab,ls in [(4,RED,'C, two','-'),(5,BLUE,'D, two','--'),(6,GREEN,'D, three','-')]:
            ax.plot(tt,yy[:,idx]/cal,c=co,ls=ls,lw=1.45,label=lab)
        for h in [-1.87,1.87]:ax.axhline(h,c=GRAY,lw=.65,ls=':')
        ax.set(xlim=(0,26),ylim=(-2.8,2.9),xlabel='Time / residence time',ylabel='Outlet / peak');line_styles(ax)
        ax.legend(loc='upper right',ncol=3,frameon=False,fontsize=6.8);label(fig,.086,.195,'c   Direct outlet histories',9,INK,'bold')
        label(fig,.68,.191,'d   Two-jump support',9,INK,'bold')
        label(fig,.68,.158,'C     1.9165',10,RED,'bold');label(fig,.82,.158,'D     1.7824',10,BLUE,'bold')
        label(fig,.68,.128,'Envelope over both signs and all sampled ages.',7.8,GRAY)
        label(fig,.68,.102,'D’s strongest scripted return reaches 1.7423.',7.8,GRAY)
        label(fig,.68,.077,'The D three-jump witness reaches 2.6134.',7.8,GRAY)
        output(fig,pdf,5)
if __name__=='__main__':make()
