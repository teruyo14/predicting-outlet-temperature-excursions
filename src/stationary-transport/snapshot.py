"""Independently march the composite command to each rotation's predicted minimum."""
from compute import here,coefficients
import numpy as np
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess,tempfile,os,time
from concurrent.futures import ProcessPoolExecutor

def snapshot(sign):
    src=here/'thermal.cpp'
    lib=Path(tempfile.gettempdir())/('thermo56_capture_'+sha256(src.read_bytes()).hexdigest()[:15]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['c++','-std=c++17','-O3','-DCAPTURE','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn=ct.CDLL(str(lib)).response;fn.argtypes=[ct.c_int]*6+[ct.c_double]+[array]*11;fn.restype=None
    nx,nz,ny,ns=192,144,72,8
    end=16.915625 if sign<0 else 17.
    n=round(end/.003125);dt=.0015625
    times=(np.arange(n*2)+.5)*dt
    command=np.zeros_like(times)
    for start,c in zip([0.,4.,8.,12.,16.35],np.array([-2,5,-4,6,-4])/6):
        command+=2*np.sin(.55)*c*((times>=start).astype(float)-(times>=start+12.35).astype(float))
    args=coefficients((nx,nz,ny),ns,.3,True,sign,sign)
    field=np.empty((nz//2,ny+ns,nx));y=np.zeros(n+1)
    fn(nx,nz//2,ny+ns,n,2,2,dt,*args,command,y,field)
    face=1.5*field[:,:,-1]-.5*field[:,:,-2]
    w=args[-1].reshape(nz//2,ny+ns)
    assert abs(np.sum(w*face)-y[-1])<2e-13
    # Reflection at the spanwise midplane recovers the full temperature field.
    dest=here/'fields';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'R{sign*4}.npz',half_field=field.astype(np.float32),
                        outlet_face=face,weights=w,Y=y[-1],time=end,ns=ns)
    print(sign,end,y[-1],w[face<-.6259196744110879].sum(),face[:,ns:].max(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(snapshot,[-1,1]))
