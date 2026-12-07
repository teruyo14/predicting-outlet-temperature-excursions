"""Marching tetrahedra on the cell-center grid. Segments are interpolated only inside the fluid."""
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib import colors
import matplotlib.pyplot as plt
from itertools import combinations
from field_plates import proj,line,wire,INK,GRAY,RED,BLUE,vol,u,snapshot,heading,label,output

def triangles(v,level):
    nx,nz,ny=v.shape
    coords=np.stack(np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(nz)+.5)/nz,(np.arange(ny)+.5)/ny,indexing='ij'),axis=-1)
    base=np.stack(np.meshgrid(np.arange(nx-1),np.arange(nz-1),np.arange(ny-1),indexing='ij'),axis=-1)
    shifts=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    I=base[...,None,:]+shifts
    P=coords[tuple(I.transpose(4,0,1,2,3))].reshape(-1,8,3)
    F=v[tuple(I.transpose(4,0,1,2,3))].reshape(-1,8)
    faces=[]
    for ids in ([0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]):
        val=F[:,ids];pt=P[:,ids,:];masks=(val>level)@np.array([1,2,4,8])
        for m in range(1,15):
            ix=np.where(masks==m)[0]
            if not len(ix): continue
            inside=[i for i in range(4) if m>>i&1];outside=[i for i in range(4) if not m>>i&1]
            def edge(a,b):
                f=((level-val[ix,a])/(val[ix,b]-val[ix,a]))[:,None]
                return pt[ix,a]+f*(pt[ix,b]-pt[ix,a])
            if len(inside)!=2:
                if len(inside)>1:inside,outside=outside,inside
                faces.append(np.stack([edge(inside[0],b) for b in outside],axis=1))
            else:
                a,b=inside;c,d=outside
                h=[edge(a,c),edge(a,d),edge(b,d),edge(b,c)]
                faces.extend(np.stack([h[i] for i in group],axis=1) for group in [(0,1,2),(0,2,3)])
    return np.concatenate(faces) if faces else np.empty((0,3,3))
def iso_view(ax,field):
    wire(ax)
    alltri=[];allcolors=[]
    for lev,hexcol in [(-.15,'#3685b5'),(.15,'#e28643')]:
        tri=triangles(field,lev)
        display=tri*np.array([6.3,1.2,1.0]);normal=np.cross(display[:,1]-display[:,0],display[:,2]-display[:,0]);mag=np.linalg.norm(normal,axis=1)
        normal/=np.maximum(mag,1e-12)[:,None]
        light=np.array([-.15,-.45,.88]);light/=np.linalg.norm(light)
        shade=.67+.33*abs(normal@light)
        alltri.append(tri);allcolors.append(colors.to_rgb(hexcol)*shade[:,None])
    tri=np.concatenate(alltri);col=np.concatenate(allcolors)
    # View from the top/front/outlet side; order triangles from far to near.
    axis=np.cross([6.3,-.94,0],[.47,.65,.99]);order=np.argsort(tri.mean(axis=1)@axis)
    tr=tri[order];polys=proj(tr[:,:,0],tr[:,:,1],tr[:,:,2])
    ax.add_collection(PolyCollection(polys,facecolors=col[order],edgecolors='face',linewidths=.12,rasterized=True))
    for x in (0,1):line(ax,(x,0,0),(x,0,1),linewidth=.6,color='#547381')
    line(ax,(0,0,0),(1,0,0),linewidth=.6,color='#547381')
    ax.set(xlim=(-1.0,6.43),ylim=(-.12,2.26),aspect='equal');ax.axis('off')
def add(pdf):
    from field_plates import cm,norm
    from matplotlib.cm import ScalarMappable
    fig=plt.figure(figsize=(11.3,8.45))
    heading(fig,6,'Hot fluid in the duct can coexist with a cold outlet',
            'Both heaters undergo the same redistribution and return. At t = 1.05, warm and cold denote changes from the initial steady field.')
    label(fig,.055,.809,'a   Isosurfaces of temperature change in the fluid',10.5,INK,'bold')
    label(fig,.61,.81,'−0.15  colder',9,BLUE,'bold');label(fig,.747,.81,'+0.15  warmer',9,RED,'bold');label(fig,.88,.81,'Flow →',9,GRAY)
    arr=[]
    for i,(c,title) in enumerate([(2,'Linear heater gradient'),(3,'Corrected cosine heater')]):
        a=snapshot(1.05,c)[:,:,2:];arr.append(a)
        left=.055+.493*i
        label(fig,left,.759,title,11,INK,'bold')
        ax=fig.add_axes([left-.006,.540,.450,.210]);iso_view(ax,a)
        f1=(a<-.15).mean()*100;f2=(a>.15).mean()*100
        label(fig,left,.525,f'Fluid volume below −0.15: {f1:.1f}%      above +0.15: {f2:.1f}%',8.6,GRAY)
    label(fig,.055,.471,'b   What the outlet probe integrates',10.5,INK,'bold')
    label(fig,.055,.433,'Flow velocity u/U',9.6,INK,'bold');label(fig,.38,.433,'Outlet, linear heater',9.6,INK,'bold');label(fig,.687,.433,'Outlet, corrected cosine',9.6,INK,'bold')
    x=vol['z'];y=vol['y'][2:];ext=[0,3,0,1]
    for i,(left,z) in enumerate([(.063,u),(.385,arr[0][-1]),(.69,arr[1][-1])]):
        ax=fig.add_axes([left,.246,.25,.15]);im=ax.imshow(z.T,origin='lower',extent=ext,aspect='equal',interpolation='nearest',cmap='viridis' if i==0 else cm,norm=None if i==0 else norm)
        if not i:im.set_clim(0,1.816)
        else:ax.contour(x,y,u.T,levels=[.5,1,1.5],colors=['#203941'],linewidths=.75)
        ax.set(xlabel='Span z/H',ylabel='Height y/H',xticks=[0,1,2,3],yticks=[0,.5,1])
        ax.tick_params(labelsize=7,length=2)
        if i==0:
            bar=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.10,pad=.38,aspect=34);bar.set_ticks([0,.5,1,1.816],labels=['0','0.5','1.0','1.82']);bar.ax.tick_params(labelsize=7,length=2)
    cbax=fig.add_axes([.731,.476,.19,.009])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=cbax,orientation='horizontal')
    cb.set_ticks([-3.2,0,3.2],labels=['−3.2','0','+3.2']);cb.ax.tick_params(labelsize=6,length=1,pad=1)
    from matplotlib.ticker import NullLocator
    cb.ax.xaxis.set_minor_locator(NullLocator());label(fig,.655,.474,'Outlet ΔT',7,GRAY)
    label(fig,.055,.189,'c   Outlet enthalpy flux',10.5,INK,'bold')
    label(fig,.055,.151,'Positive and negative contributions',8.6,GRAY);label(fig,.055,.116,'use the local velocity as weight.',8.6,GRAY)
    for i,a in enumerate(arr):
        z=a[-1];plus=np.mean(u*np.maximum(z,0));minus=np.mean(u*np.minimum(z,0))
        left=.385+.304*i
        label(fig,left,.157,f'{plus:+.4f}  {minus:+.4f}  =  {plus+minus:+.4f}',11.4,INK,'bold')
        label(fig,left,.115,f'{100*np.mean(z>0):.1f}% of the outlet area is warmer than its initial state.',7.8,GRAY)
    label(fig,.055,.051,'Surfaces interpolate changes in fluid cell-center temperature, with no extrapolation to the walls. Black contours in the outlet maps show u/U = 0.5, 1.0, 1.5.',8,GRAY)
    output(fig,pdf,6)
