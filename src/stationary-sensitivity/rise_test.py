"""Recompute a matched-grid positive-rotation step and locate splitting and closure at fixed threshold."""
import argparse,io
from pathlib import Path
from zipfile import ZipFile
import sys,csv
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import lfilter

d=2*np.sin(.55)
limit=.6259196744110879

def filtered(g,dt,kind,s):
    if s==0: return g.copy()
    x=np.pad(g,(0,int(np.ceil(36*s/dt))+2))
    if kind=='exponential':
        a=np.exp(-dt/s); b=-np.expm1(-dt/s); f=1-b*s/dt
        return lfilter([f,b-f],[1,-a],x)
    width=np.sqrt(12)*s
    mass=np.r_[0,np.cumsum((x[:-1]+x[1:])*.5*dt)]
    at=np.maximum(0,np.arange(len(x))*dt-width)
    i=np.minimum((at/dt).astype(int),len(x)-2); off=at-i*dt
    return (mass-mass[i]-x[i]*off-(x[i+1]-x[i])*off**2/(2*dt))/width

def peaks(g,dt,kind,sd):
    x=filtered(g,dt,kind,sd); taps=np.array([-2,5,-4,6,-4])/6
    starts=np.rint(np.array([0,4,8,12,16.35])/dt).astype(int)
    h=np.zeros(len(x)+starts[-1]+2)
    for c,s in zip(taps,starts): h[s:s+len(x)]+=c*x
    def M(l):
        k=int(l/dt); f=l/dt-k
        a=h[k:-1];b=h[k+1:];c=h[:len(a)];e=h[1:len(a)+1]
        return d*max(np.max(abs((1-f)*a+f*b-c)),np.max(abs(b-(f*c+(1-f)*e))))
    # Min over the continuous interval between the two confirmed maxima; identify both local peaks independently.
    def bound(a,b,sign):
        xx=np.arange(round(a/dt),round(b/dt)+1)*dt
        z=np.array([sign*M(v) for v in xx]);i=z.argmin()
        sol=minimize_scalar(lambda l:sign*M(l),bounds=(max(a,xx[i]-dt),min(b,xx[i]+dt)),method='bounded',options={'xatol':1e-10})
        return sign*min(sol.fun,z[i])
    return bound(4.04,4.30,1),bound(3.95,4.05,-1),bound(4.30,4.40,-1)

def main(root,out):
    sys.path.insert(0,str(root/'science'));from compute import model, coefficients
    from scipy import __version__
    dt=.003125;n=3200;shape=(160,112,56)
    file=out/'rise_R4_c0.6.npz'
    if not file.exists():
        y=np.zeros(n+1); model()(160,56,64,n,2,2,dt/2,*coefficients(shape,8,.6,True,1,1),np.ones(n*2),y)
        assert np.isfinite(y).all()
        np.savez_compressed(file,time=np.arange(n+1)*dt,g=y)
    with ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as z:
        a=np.load(io.BytesIO(z.read('160x112x56_R4_C0.6_tilt_-1.npz')))
        old=(a['g'],a['time'][1])
    lbfile=out/'rise_D3Q27_R4_c0.6.npz'
    if not lbfile.exists():
        with ZipFile(root/'base/gpu/PRFluids_A100_PRODUCTION_results.zip') as archive:
            u=np.load(io.BytesIO(archive.read('q27_h64_x33_r4.npz')))['u']
        y=np.zeros(n+1); model()(160,56,64,n,2,2,dt/2,*coefficients(shape,8,.6,True,supplied=u),np.ones(n*2),y)
        assert np.isfinite(y).all()
        np.savez_compressed(lbfile,time=np.arange(n+1)*dt,g=y)
    rows=[]
    for label,(g,dt) in [('explicit_D3Q27_DC',old),('factored_MAC_RC',(np.load(file)['g'],dt)),('factored_D3Q27_RC',(np.load(lbfile)['g'],dt))]:
        for kind in ['box','exponential']:
            from functools import lru_cache
            get=lru_cache(None)(lambda s:peaks(g,dt,kind,s))
            outrow=dict(configuration=label,kernel=kind)
            for i,k in enumerate(['split','left_closes','right_closes']):
                outrow[k]=brentq(lambda s:get(s)[i]-limit,0.,.4,xtol=1e-8)
            rows.append(outrow);print(outrow,flush=True)
    with (out/'rise_boundaries.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);a=p.parse_args();main(a.archive.resolve(),a.output)
