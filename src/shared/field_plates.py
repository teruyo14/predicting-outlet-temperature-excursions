import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, AsinhNorm
cm=LinearSegmentedColormap.from_list('thermal',['#1c3269','#3378ad','#93c8d8','#faf9f2','#efbc82','#ce683b','#912b2d'])
norm=AsinhNorm(linear_width=.20,vmin=-3.2,vmax=3.2)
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
