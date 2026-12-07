"""Two-heater higher-order transport on the four reference D3Q27 velocity fields."""
from io import BytesIO
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from compute import here,coefficients,model
import numpy as np
base=Path(os.environ.get('THERMAL_BASE_DATA',here.parent/'base'))
def solve(case):
    r,port=case
    with ZipFile(base/'gpu/PRFluids_A100_PRODUCTION_results.zip') as arc:
        with np.load(BytesIO(arc.read(f'q27_h64_x33_r{r:g}.npz'))) as d:u=d['u']
    nx,nz,ny,ns=160,112,56,8
    args=coefficients((nx,nz,ny),ns,.6,True,supplied=u)
    spot=np.arange(nx//2)+.5;spot=2*spot/(nx//2)-1
    spot/=np.sqrt(np.mean(spot*spot)*.5)
    q=np.zeros(nx);q[:nx//2] = spot if port=='up' else 0
    if port=='down':q[nx//2:]=spot
    source=args[-2].reshape(nz//2,ny+ns,nx);source[:,0,:]=q/(.2/ns*.6)
    n=3200;sub=2;y=np.zeros(n+1)
    model()(nx,nz//2,ny+ns,n,sub,2,.003125/sub,*args,np.ones(n*sub),y)
    assert np.isfinite(y).all() and abs(y[-1])<1.e-6
    dest=here/'ports';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'R{r:g}_{port}.npz',time=np.arange(n+1)*.003125,g=y)
    print(r,port,y.max(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(solve,[(r,p) for r in [-4,-2.5,2.5,4] for p in ['up','down']]))
