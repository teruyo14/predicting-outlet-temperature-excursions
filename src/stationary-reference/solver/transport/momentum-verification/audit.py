"""Validate the discrete heat solve and compare independent momentum solvers at fixed thermal grid."""
import csv,json,sys
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from heat import run,SAMPLE,assemble,D,clock,TAPS,train,projection,FROZEN
from flow_compare import ROOT,OUT,write,reference
from production import GRIDS

def archive(grid,port,r,capacity):
    name='PRFluids_Delay_GPU_results.zip' if grid in GRIDS[:2] else 'PRFluids_LongInterval_GPU_results.zip'
    directory='gpu52' if grid in GRIDS[:2] else 'long53'
    key=f'{grid}_R{r}_C{capacity}_{port}_-1.npz'
    from hashlib import sha256
    with ZipFile(ROOT/directory/name) as z:
        manifest={v[66:]:v[:64] for v in z.read('SHA256SUMS.txt').decode().splitlines()}
        b=z.read(key);assert sha256(b).hexdigest()==manifest[key]
        with np.load(BytesIO(b)) as f:return f['g']

def wave(method,h,grid,sub=4,end=10.,direct=0,suffix=''):
    return np.load(OUT/f'{method}_{h}_{grid}_{sub}_{end:g}_{direct}{suffix}.npz')['g']

def read_band(g):
    signal=train(g,SAMPLE,clock(.35))
    bands=[(l,r) for l,r in projection(signal,SAMPLE,FROZEN) if 11<l and r<14]
    idx=round(12.35/SAMPLE)
    n=round(17.5/SAMPLE)+1
    actual=D*(np.pad(signal,(0,n))[:n]-np.pad(signal,(idx,n))[:n])
    lo=round(16.35/SAMPLE);j=lo+np.argmax(abs(actual[lo:]))
    return actual,dict(p=g.max(),t_peak=j*SAMPLE,center=actual[j],margin=abs(actual[j])-FROZEN,
                    left=bands[0][0] if bands else '',right=bands[0][1] if bands else '',
                    width=bands[0][1]-bands[0][0] if bands else 0.)
def small():
    u=reference(16,-4);grid=(12,8,4);nx,nz,ny=grid
    A,m,src,ux,_=assemble(u,*grid,wall_capacity=.3)
    gen=-sparse.diags(1/m)@A
    # Augment with one constant coordinate for the heater forcing.
    B=sparse.bmat([[gen,sparse.csr_matrix((src/m)[:,None])],[None,sparse.csr_matrix((1,1))]],format='csr')
    start=np.zeros(len(m)+1);start[-1]=1
    temp=expm_multiply(B,start,start=0,stop=.25,num=41)[:,:-1].reshape(41,nx,nz,ny+2)
    ref=(temp[:,-1,:,2:]*ux).sum((1,2))/ux.sum()
    rows=[]
    for sub in (1,2,4,8):
        g=run(u,grid,sub,.25)
        rows.append(dict(sub=sub,dt=SAMPLE/sub,max_abs=np.max(abs(g-ref))))
    assert rows[-1]['max_abs']<rows[0]['max_abs']/48
    write('heat_time_exact.csv',rows)

def summarize():
    summaries=[];errors=[];refinement=[];steps=[]
    for grid in GRIDS:
        gpu=archive(grid,'tilt',-4,.3)
        for method,g in [('LBM-GPU',gpu),('LBM-CPU',wave('LBM',64,grid)),('MAC-CPU',wave('MAC',64,grid))]:
            expect,r=read_band(g)
            r.update(grid=grid,method=method,independent_center='',direct_diff='')
            if grid in GRIDS[2:] and method in ('LBM-GPU','MAC-CPU'):
                direct=archive(grid,'remote',-4,.3) if method=='LBM-GPU' else wave('MAC',64,grid,4,17.5,1)
                r['direct_diff']=np.max(abs(direct-expect));r['independent_center']=direct[round(r['t_peak']/SAMPLE)]
                assert r['direct_diff']<1e-8
            summaries.append(r)
        mac=wave('MAC',64,grid);lbm=wave('LBM',64,grid)
        errors.append(dict(grid=grid,cpu_gpu_lbm=np.max(abs(lbm-gpu)),peak_cpu_gpu_lbm=lbm.max()-gpu.max(),
                           cross_method=np.max(abs(mac-lbm)),peak_cross_method=mac.max()-lbm.max()))
    for grid in [GRIDS[1],GRIDS[-1]]:
        for h in (32,48,64,96):
            g=wave('MAC',h,grid);_,r=read_band(g);refinement.append(dict(grid=grid,h=h,**r))
        for method in ('MAC','LBM'):
            for sub in (2,4,8):
                g=wave(method,64,grid,sub,.75 if sub!=4 else 10.)[:121]
                steps.append(dict(grid=grid,method=method,sub=sub,dt=SAMPLE/sub,p=g.max(),p_gpu=archive(grid,'tilt',-4,.3).max()))
    write('bands.csv',summaries);write('wave_errors.csv',errors);write('momentum_refinement.csv',refinement);write('thermal_timestep.csv',steps)

if __name__=='__main__':
    small()
    if '--small' not in sys.argv:summarize()
