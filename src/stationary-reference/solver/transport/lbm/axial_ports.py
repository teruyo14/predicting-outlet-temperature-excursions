"""Matched upstream/downstream zero-net wall heaters on one rotating flow."""
from pathlib import Path
import argparse
import numpy as np
from scipy import sparse
from thermal import assemble
from delay_response import D, filtered

def heaters(nx):
    s=2*(np.arange(nx//2)+.5)/(nx//2)-1
    s=s/np.sqrt(np.mean(s*s)/2)
    profiles=np.zeros((nx,2))
    profiles[:nx//2,0]=s;profiles[nx//2:,1]=s
    assert np.allclose(profiles.mean(axis=0),0) and np.allclose(np.mean(profiles**2,axis=0),1)
    return profiles

def solve(root,out,r,c,grid=(64,32,16)):
    nx,nz,ny=grid;nk=ny+2
    with np.load(root/f'q27_h64_x33_r{r:g}.npz') as f:u=f['u']
    A,m,_,ux,_=assemble(u,nx,nz,ny,centered=False,wall_capacity=c)
    rate=sparse.diags(1/m)@A;clock=.00625
    sub=int(np.ceil(clock*rate.diagonal().max()/.82));dt=clock/sub
    P=(sparse.eye(len(m),format='csr')-dt*rate).tocsr();P.eliminate_zeros()
    if P.data.min() < -1e-12:raise ValueError('propagator')
    profiles=heaters(nx)
    src=dt*np.repeat(profiles,nz,axis=0)/m[::nk,None]
    state=np.zeros((len(m),2));g=np.zeros((round(10/clock)+1,2))
    w=np.zeros((nz,nk));w[:,2:]=ux/ux.sum();w=w.ravel()
    peak_states=np.zeros((2,nx,nz,nk),dtype='float32');peaks=np.zeros(2)
    for i in range(1,len(g)):
        for _ in range(sub):state=P@state;state[::nk]+=src
        g[i]=w@state[-nz*nk:]
        if r==4 and c==.6:
            for j in np.flatnonzero(g[i]>peaks):
                peaks[j]=g[i,j];peak_states[j]=state[:,j].reshape(nx,nz,nk)
    if np.any(abs(g[-1])>2e-4*g.max(axis=0)):raise ValueError('tail')
    extra=dict(peak_fields=peak_states,weights=ux/ux.sum()) if r==4 and c==.6 else {}
    label='' if tuple(grid)==(64,32,16) else f'_{nx}x{nz}x{ny}'
    np.savez_compressed(out/f'ports_R{r:g}_c{c:g}{label}.npz' ,g=g,dt=dt,clock=clock,R=r,capacity=c,
                        steps=(len(g)-1)*sub,source=profiles,grid=grid,**extra)
    print(r,c,'peaks',g.max(axis=0),'times',clock*np.argmax(g,axis=0),flush=True)

def analyze(out):
    from thermal import save_csv
    from delay_response import projection
    rows=[]
    for p in sorted(out.glob('ports_R*.npz')):
        with np.load(p) as f:g=f['g'];dt=float(f['clock']);r=float(f['R']);c=float(f['capacity'])
        for kind,sd in [('step',0),('box',.06),('exponential',.06)]:
            signals=[filtered(g[:,k],dt,kind,sd) for k in range(2)]
            for i,j in ((0,1),(1,0)):
                x,z=signals[i],signals[j]
                for lag in (0.,1.,2.,4.):
                    ct=round(lag/dt);h=np.zeros(len(x)+ct+1)
                    h[:len(x)]+=x;h[ct:ct+len(z)]-=z;h/=np.sqrt(2)
                    expected=lag+(np.argmax(z)-np.argmax(x))*dt
                    peak_spacing=abs(np.argmax(h)-np.argmin(h))*dt
                    full=D*np.ptp(h);iso=D*(x.max()+z.max())/np.sqrt(2);cut=.99*full
                    parts=projection(h,dt,cut)
                    rows.append(dict(record=p.stem,R=r,capacity=c,first=('up' if i==0 else 'down'),
                                     kernel=kind,sd=sd,delay=lag,t_first=np.argmax(x)*dt,
                                     t_second=np.argmax(z)*dt,from_peaks=expected,from_full=peak_spacing,
                                     M=full,M_pred=iso,cut=cut,bands=len(parts),
                                     intervals=' '.join(f'{a:.7f} {b:.7f}' for a,b in parts)))
    save_csv(out/'port_delays.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--r',type=float);p.add_argument('--capacities',nargs='+',type=float,default=[.3,.6,1.2]);p.add_argument('--grid',nargs=3,type=int,default=(64,32,16));a=p.parse_args()
    if a.r is None:analyze(a.out)
    else:
        for c in a.capacities:solve(a.root,a.out,a.r,c,tuple(a.grid))
