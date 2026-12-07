"""CUDA batched direct solver and a host replay of the same kernel sources."""
import ctypes as ct, subprocess
from reference import *
class Backend:
    def __init__(self,replay=False):
        self.replay=replay
        src=ROOT/'code/kernels.cu'
        if replay:
            self.xp=np
            lib=OUT/('replay-'+sha(src)[:12]+'.so')
            if not lib.exists():subprocess.run(['c++','-x','c++','-std=c++17','-ffp-contract=off','-DCPU_REPLAY','-O3','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
            self.module=ct.CDLL(str(lib))
        else:
            import cupy as cp
            self.xp=cp
            self.module=cp.RawModule(code=src.read_text(),options=('--std=c++11','--fmad=false'))
        self.kernels={name:getattr(self.module,name) if replay else self.module.get_function(name) for name in ('rhs','ysweep','zsweep','xsweep','readout')}
    def launch(self,name,n,args):
        f=self.kernels[name]
        if self.replay:
            vals=[ct.c_int(int(v)) if isinstance(v,np.integer) else ct.c_double(v) if isinstance(v,(float,np.floating)) else ct.c_void_p(v.ctypes.data) for v in args]
            f.restype=None;f(*vals)
        else:f(((n+127)//128,),(128,),args)
    def host(self,x):return x if self.replay else self.xp.asnumpy(x)
    def prepared(self,cf):return tuple(self.xp.asarray(z) for z in cf[:-1])+(np.float64(cf[-1]),)
    def traces(self,flow,grid,device,phases,lags):
        xp=self.xp;a,p,r=flow;h,nx,ns,hm,nt,bf,hf=GRIDS[grid];nz=a*h;ny=h+ns;cs=nz*ny;B=len(phases)
        g,inv,fac,q,wall=device
        shift=xp.asarray(np.asarray(phases,np.int32)*(p*bf//PHASES))
        stop=xp.asarray(np.rint(np.asarray(lags)*bf).astype(np.int32))
        T=xp.zeros((B,cs,nx),dtype=xp.float64);D=xp.empty_like(T);out=xp.zeros((B,END*SAMPLE+1));mix=xp.empty((B,cs))
        dt=np.float64(1/hf);s=np.float64(dt/2);sz=tuple(map(np.int32,(B,nx,nz,ny,p*bf)));ns=np.int32(ns)
        for b in range(END*bf):
            common=sz+(np.int32(b),shift,g)
            for _ in range(hf//bf):
                self.launch('rhs',B*cs*nx,common+(ns,stop,dt,wall,q,T,D))
                self.launch('ysweep',B*nz*nx,common+(s,D))
                self.launch('zsweep',B*ny*nx,common+(s,D))
                self.launch('xsweep',B*cs,common+(ns,s,wall,inv,fac,T,D))
            if (b+1)%(bf//SAMPLE)==0:
                self.launch('readout',B*cs,common+(T,mix))
                out[:,(b+1)//(bf//SAMPLE)]=mix.sum(1)
        result=self.host(out)
        if not np.isfinite(result).all() or np.max(abs(result))>=5:raise ArithmeticError('non-finite or out-of-range direct trace')
        return result
def parity(engine):
    flow=(2,1,-4);grid='coarse';cf=coefficients(flow,grid);phases=[0,5];lags=[END+1,.625]
    y=engine.traces(flow,grid,engine.prepared(cf),phases,lags)
    err=float(np.max(abs(y-np.stack([cpu_trace(flow,grid,cf,i,l) for i,l in zip(phases,lags)]))))
    if err>3e-10:raise ValueError(('CPU/native parity failed',err))
    return err
if __name__=='__main__':print('host-kernel replay max difference',parity(Backend(replay=True)))
