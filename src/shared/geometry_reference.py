"""Full three-dimensional reference integration."""
from design import *
from scipy.interpolate import RegularGridInterpolator
import ctypes as ct, os, subprocess, time, sys
from concurrent.futures import ProcessPoolExecutor,as_completed
def overlap(n,m):
    x=np.arange(n+1)/n;y=np.arange(m+1)/m
    return n*np.maximum(0,np.minimum(x[1:,None],y[None,1:])-np.maximum(x[:-1,None],y[None,:-1]))
def thermal_inputs(a,re,r,c,k_wall,alpha,nx,h,ns,profile,hm=40,length=50.,wall_depth=.2):
    nz,ny=int(round(a*h)),h
    with np.load(pathflow(a,re,r,hm)) as f: us=f['u'][0]
    ux=overlap(nz,us.shape[0])@us@overlap(ny,us.shape[1]).T
    assert ux.min()>0 and abs(ux.mean()-us.mean())<2e-12
    if r:
        with np.load(pathflow(a,re,r,hm)) as f: vf,wf=f['v'],f['w']
        # Recover the cross-sectional streamfunction on MAC corners from normal fluxes.
        psi=np.zeros((wf.shape[0]+2,hm+1));psi[1:-1,1:]=np.cumsum(wf,axis=1)/hm
        assert np.max(abs(psi[:,-1]))<2e-9
        psi[:,-1]=0
        assert np.max(abs(-hm*np.diff(psi,axis=0)[:,1:-1]-vf))<2e-9
        interp=RegularGridInterpolator((np.linspace(0,a,len(psi)),np.linspace(0,1,hm+1)),psi)
        z,y=np.meshgrid(np.linspace(0,a,nz+1),np.linspace(0,1,h+1),indexing='ij')
        psi=interp((z,y))
        v=-h*np.diff(psi,axis=0); w=h*np.diff(psi,axis=1)
    else:v=np.zeros((nz,h+1));w=np.zeros((nz+1,h))
    div=h*np.max(np.abs(np.diff(v,axis=1)+np.diff(w,axis=0)));assert div<1e-8
    thickness=np.r_[np.full(ns,wall_depth/ns),np.full(ny,1/h)]
    k=np.r_[np.full(ns,k_wall),np.ones(ny)];cap=np.r_[np.full(ns,c),np.ones(ny)]
    vol=thickness*cap; face=alpha/(thickness[:-1]/(2*k[:-1])+thickness[1:]/(2*k[1:]))
    lo=np.tile(np.r_[0,face]/vol,(nz,1));hi=np.tile(np.r_[face,0]/vol,(nz,1))
    back=np.tile(alpha*k/cap*h*h,(nz,1));front=back.copy();back[0]=0;front[-1]=0
    lo[:,ns:]+=(length/2)*h*v[:,:-1];hi[:,ns:]-=(length/2)*h*v[:,1:]
    back[:,ns:]+=(length/2)*h*w[:-1];front[:,ns:]-=(length/2)*h*w[1:]
    speed=np.pad(ux,((0,0),(ns,0))); wall=np.tile(np.r_[np.full(ns,alpha*k_wall/c*(nx/length)**2),np.zeros(ny)],(nz,1))
    x=(np.arange(nx)+.5)/nx
    x=2*x-1 if profile=="full" else 1-4*abs(x-.5)
    x/=np.sqrt(np.mean(x*x))
    source=np.zeros((nz,ns+ny,nx));source[:,0]=x/vol[0]
    return [np.ascontiguousarray(v.ravel(),dtype='d') for v in [lo,hi,back,front,nx*speed,wall,source,speed/speed.sum()]],div
def compile_kernel():
    src=ROOT/'code/thermal.cpp'; lib=ROOT/'results'/('thermal-'+sha(src)[:12]+'.so')
    if not lib.exists():
        tmp=lib.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(tmp)],check=True);tmp.replace(lib)
    return lib
LEVELS={'coarse':(96,16,4,1),'medium':(128,24,6,2),'fine':(160,32,8,3)}
SENTINELS=(0,7,8,15)
def check():
    f=OUT/'prediction_lock.json';checksum=sha(f)
    assert checksum==(OUT/'prediction_lock.sha256').read_text().split()[0]
    doc=json.loads(f.read_text())
    for file,digest in doc['files'].items():assert sha(ROOT/file)==digest,file
    for row in doc['rows']:assert sha(OUT/'predicted'/row['file'])==row['sha']
    return checksum,doc
def tasks(doc):
    t=[(case,sign,name,grid,None) for i,case in enumerate(cases()) for sign in [-1,1] for name in ['full','split'] for grid in (['coarse','medium','fine'] if i in SENTINELS else ['coarse','medium'])]
    table={(r['case'],r['sign']):r for r in doc['rows']}
    for i in SENTINELS:
        case=cases()[i]
        for sign in [-1,1]:t.append((case,sign,'return','medium',table[key(case),sign]['split32']['lag']))
    return t
def direct(item,lock,directory=None):
    case,sign,name,grid,lag=item; start=time.monotonic();a,re,r,c,k,alpha,group=case
    out=OUT/'direct' if directory is None else directory
    dest=out/(key(case)+f'_{sign:+d}_{name}_{grid}.npz')
    if dest.exists():
        with np.load(dest) as z:assert str(z['lock'])==lock
        return dest.name
    nx,h,ns,sub=LEVELS[grid];dt=1/(320*sub)
    vectors,div=thermal_inputs(a,re,r*sign,c,k,alpha,nx,h,ns,name)
    fn=ct.CDLL(str(compile_kernel())).response;ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int]*6+[ct.c_double]+[ptr]*10;fn.restype=None
    def integrate(T):
        n=T*320;y=np.zeros(n+1);cmd=np.ones(n*sub)
        if lag is not None:cmd[round(lag/dt):]=0.
        fn(nx,round(a*h),h+ns,n,sub,2,dt,*vectors,cmd,y)
        assert np.isfinite(y).all()
        return y
    y=integrate(6); extend=abs(y[-1])>.01*np.max(abs(y)) or np.argmax(abs(y))>.9*(len(y)-1)
    if extend:y=integrate(10)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,t=np.arange(len(y))/320,y=y,lock=lock,lag=np.nan if lag is None else round(lag/dt)*dt,div=div,extended=extend,seconds=time.monotonic()-start)
    tmp.replace(dest);return dest.name
if __name__=='__main__':
    lock,doc=check();(OUT/'direct').mkdir(exist_ok=True);compile_kernel();jobs=tasks(doc)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        futures=[pool.submit(direct,it,lock) for it in jobs]
        for i,f in enumerate(as_completed(futures),1):print(f'{i}/{len(jobs)} {f.result()}',flush=True)

