"""Matched post hoc sensitivity of 16-phase forecasts against archived direct pulses."""
import os,sys,json,io,csv,subprocess,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
CODE=ROOT/'revision74/bundle/code'
sys.path.insert(0,str(CODE))
from design import CASES
ORIGINAL=ROOT/'revision74/build/cache'
ARCHIVE=ROOT/'revision75/analysis/Rotating_Duct_R74_GPU_Results.zip'
if not ARCHIVE.exists():
    ARCHIVE=ROOT/'Rotating_Duct_R74_GPU_Results.zip'
selected=[c for c in CASES if c['fine'] and ((c['width']==4)^(c['period']==2)^(c['re']==15))==0]
assert len(selected)==8
def integrate(flow,basis):
    """R74 modal update, parameterized only by rank and snapshot count."""
    from predict import CLOCK,END,PHASES,SAMPLE,profile
    _,p,_=flow
    lam,axial,b,U,C,W=basis
    rank=len(lam);nx=72;nt=len(U);dt=1/CLOCK
    starts=(np.arange(PHASES)*p*CLOCK//PHASES);last=int(starts[-1])+END*CLOCK
    state=np.zeros((PHASES,nx,rank));prior=np.zeros_like(state);source=profile(nx)[:,None]*b
    y=np.zeros((PHASES,END*SAMPLE+1));lap=np.zeros_like(state);grad=lap.copy();names=np.arange(PHASES)
    dphase=CLOCK*p/nt
    for n in range(last):
        x=n/dphase;j=int(x)%nt;w=x-int(x);jj=(j+1)%nt
        Um=(1-w)*U[j]+w*U[jj];Cm=(1-w)*C[j]+w*C[jj]
        grad[:,0]=2*state[:,0];grad[:,1]=1.5*state[:,1]-2.5*state[:,0]
        grad[:,2:]=1.5*state[:,2:]-2*state[:,1:-1]+.5*state[:,:-2]
        lap[:,0]=state[:,1]-state[:,0];lap[:,-1]=state[:,-2]-state[:,-1]
        lap[:,1:-1]=state[:,2:]-2*state[:,1:-1]+state[:,:-2]
        cur=state@Cm.T-nx*grad@Um.T+nx**2*lap@axial
        state+=dt/(1+.5*dt*lam)*(-lam*state+1.5*cur-.5*prior+((n>=starts)[:,None,None]*source))
        prior=cur
        if (n+1)%(CLOCK//SAMPLE)==0:
            age=(n+1-starts)//(CLOCK//SAMPLE);sel=(age>=0)&(age<=END*SAMPLE);x=(n+1)/dphase;j=int(x)%nt;w=x-int(x)
            obs=(1-w)*W[j]+w*W[(j+1)%nt]
            y[names[sel],age[sel]]=(1.5*state[sel,-1]-.5*state[sel,-2])@obs
    assert np.isfinite(y).all() and np.max(abs(y))<5
    return y

def run(c):
    from context74 import configure
    with tempfile.TemporaryDirectory() as folder:
        flow=configure(c,folder)
        import predict,orbit
        original=ORIGINAL/c['id']/'orbits'/(orbit.key(flow)+'_h16_n64.npz')
        def project(path,rank=32):
            with patch.object(predict,'path',return_value=path):return predict.modes(flow,rank)
        def remap(path):
            a=flow[0]
            with np.load(path) as z:u,v,w=z['u'],z['v'],z['w']
            # Nested 32:16 mesh. Average axial cell areas and face-normal fluxes.
            uc=u.reshape(len(u),a*16,2,16,2).mean(axis=(2,4))
            vc=v[:,:,1::2].reshape(len(v),a*16,2,15).mean(axis=2)
            wc=w[:,1::2,:].reshape(len(w),a*16-1,16,2).mean(axis=3)
            assert np.max(abs(np.diff(np.pad(vc,((0,0),(0,0),(1,1))),axis=2)+np.diff(np.pad(wc,((0,0),(1,1),(0,0))),axis=1)))<1e-8
            dest=Path(folder)/'restricted.npz';np.savez(dest,u=uc,v=vc,w=wc);return dest
        with np.load(ROOT/'revision74/bundle/forecasts'/(c['id']+'.npz')) as z: locked=z['phase']
        with ZipFile(ARCHIVE) as arc:
            direct={}
            for grid in ('gpu32','gpu48'):
                direct[grid]=np.stack([np.load(io.BytesIO(arc.read(f"raw/{grid}/{c['id']}/phase{i:02d}.npz")))['y'][1:] for i in range(16)])
        rows=[]
        def score(name,basis):
            y=integrate(flow,basis)
            if name=='locked32':assert np.max(abs(y-locked))<1e-9
            pred=abs(predict.pulses(y,flow[1],'phase')).max(-1)
            for grid,ref in direct.items():
                true=abs(ref).max(-1);err=100*(pred/true-1)
                rows.append(dict(case=c['id'],variant=name,grid=grid,bias=err.mean(),mae=abs(err).mean(),over=int((err>0).sum()),fp=int(((pred>.23)&(true<=.23)).sum()),fn=int(((pred<=.23)&(true>.23)).sum()),n=err.size))
        score('locked32',project(original));score('rank64',project(original,64))
        score('momentum32',project(remap(orbit.orbit(flow,32,64))))
        denser=project(orbit.orbit(flow,16,128))
        score('time128_save64',tuple(denser[:3])+tuple(x[::2] for x in denser[3:]))
        score('time128_save128',denser)
        return rows
if __name__=='__main__':
    if len(sys.argv)>1:
        c=next(c for c in selected if c['id']==sys.argv[1]);print(json.dumps(run(c)));sys.exit()
    def task(c):
        env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        a=subprocess.check_output([sys.executable,__file__,c['id']],env=env,text=True)
        print(c['id'],flush=True);return json.loads(a)
    with ThreadPoolExecutor(4) as pool:rows=sum(list(pool.map(task,selected)),[])
    with (OUT/'periodic.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
