"""GPU production for delayed wall heating, with resumable deterministic double precision solves."""
from pathlib import Path
import hashlib,json,zipfile,os
import numpy as np
from scipy import sparse
from thermal import assemble, save_csv
from delay_response import D,FROZEN,clock,TAPS,filtered,projection,train
from axial_ports import heaters

# The captured graph contains an even number of steps. The state is always in buffer x at readout.
CUDA=r"""
extern "C" __global__ void heat(int n,const int* row,const int* col,const double* val,
  const double* src,const double* levels,const int* base,int j,const double* x,double* z){
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i>=n)return;
  double v=levels[base[0]+j]*src[i];
  for(int k=row[i];k<row[i+1];++k)v+=val[k]*x[col[k]];
  z[i]=v;
}
extern "C" __global__ void advance(int* base,int n){if(threadIdx.x==0)base[0]+=n;}
"""
CLOCK=.00625
DIRECT=[(0.,4.175),(.11,4.),(.11,4.175),(.11,4.35),(.14,4.)]
def plan():
    grids=((144,96,48),(160,112,56));rot=(-4.,-2.5,2.5,4.)
    jobs=[(g,r,c,'tilt',-1) for g in grids for r in rot for c in (.3,.6,1.2)]
    jobs.extend((g,r,.6,port,-1) for g in grids for r in rot for port in ('up','down'))
    jobs.extend((grids[-1],4.,.6,'direct',k) for k in range(len(DIRECT)))
    jobs.extend((grids[-1],4.,.6,'spatial',k) for k in range(3))
    assert len(jobs)==len(set(jobs))==48
    return jobs

def tag(spec):
    g,r,c,port,k=spec
    return f'{g[0]}x{g[1]}x{g[2]}_R{r:g}_C{c:g}_{port}_{k}'
def atomic(path,**kwargs):
    tmp=path.with_suffix('.writing.npz')
    np.savez_compressed(tmp,**kwargs);os.replace(tmp,path)
def load_result(path,key):
    with np.load(path) as a:
        if str(a['key'])!=key:raise RuntimeError(f'Result provenance conflict: {path}')
        return a['g']
def fingerprint(src):
    h=hashlib.sha256()
    for path in sorted(src.glob('*.py'))+sorted(src.glob('*.npz')):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()
def calculate(src,out,spec,stamp,cpu=False,progress=True):
    from tqdm.auto import tqdm
    shape,r,c,port,k=spec;nx,nz,ny=shape;nk=ny+2
    name=tag(spec);dst=out/(name+'.npz');part=out/(name+'.resume.npz')
    key=stamp+'|'+name+('|CPU' if cpu else '|CUDA')
    if dst.exists():return load_result(dst,key)
    with np.load(src/f'q27_h64_x33_r{r:g}.npz') as a:velocity=a['u']
    A,m,source,ux,_=assemble(velocity,nx,nz,ny,centered=False,wall_capacity=c)
    if port in ('up','down'):
        source[:]=0;source[::nk]=np.repeat(heaters(nx)[:,int(port=='down')],nz)
    if port=='spatial':
        profiles=heaters(nx);source[:]=0
        source[::nk]=np.repeat((profiles[:,0]-profiles[:,1])/np.sqrt(2),nz)
    rate=sparse.diags(1/m)@A
    sub=2*int(np.ceil(CLOCK*rate.diagonal().max()/(2*.82)));dt=CLOCK/sub
    P=(sparse.eye(len(m),format='csr')-dt*rate).tocsr();P.eliminate_zeros();P.sort_indices()
    if min(P.data)<-1e-12:raise ArithmeticError('update lost positivity')
    src_dt=dt*source/m
    end=24 if port=='direct' else 6 if port=='spatial' else 10;times=np.arange(round(end/CLOCK)+1)*CLOCK
    n=(len(times)-1)*sub
    levels=np.ones(n)
    if port=='direct':
        sd,lg=DIRECT[k];t=(np.arange(n)+.5)*dt;levels[:]=0.
        def ramp(t):return np.clip(t/(np.sqrt(12)*sd),0,1) if sd else (t>=0).astype(float)
        for ti,v in zip(clock(.35),TAPS):levels+=D*v*(ramp(t-ti)-ramp(t-ti-lg))
    if port=='spatial':
        t=(np.arange(n)+.5)*dt;levels=D*(t<(.3,.68125,1.1)[k]).astype(float)
    w=np.zeros((nz,nk));w[:,2:]=ux/ux.sum();w=w.ravel()
    state=np.zeros(len(m));ys=np.zeros_like(times);energy=np.zeros_like(times);start=0
    if part.exists():
        with np.load(part) as a:
            if str(a['key'])!=key:raise RuntimeError('checkpoint identity differs')
            state,ys,energy,start=a['state'],a['ys'],a['energy'],int(a['done'])
    if cpu:
        xp=np;x=state;mass=m;weights=w
    else:
        import cupy as cp
        xp=cp;stream=cp.cuda.Stream(non_blocking=True)
        with stream:
            x=cp.asarray(state);z=cp.empty_like(x);base=cp.asarray([start*sub],dtype=cp.int32)
            mass=cp.asarray(m);weights=cp.asarray(w)
            gpu=(cp.asarray(P.indptr,dtype=cp.int32),cp.asarray(P.indices,dtype=cp.int32),
                 cp.asarray(P.data),cp.asarray(src_dt),cp.asarray(levels),base)
            heat=cp.RawKernel(CUDA,'heat');advance=cp.RawKernel(CUDA,'advance')
            heat.compile();advance.compile();stream.synchronize()
            blocks=((len(m)+255)//256,);count=np.int32(len(m))
            stream.begin_capture()
            for j in range(sub):
                before,after=(x,z) if j%2==0 else (z,x)
                heat(blocks,(256,),(count,*gpu,np.int32(j),before,after),stream=stream)
            advance((1,),(1,),(base,np.int32(sub)),stream=stream)
            graph=stream.end_capture()
    from contextlib import nullcontext
    with (nullcontext() if cpu else stream):
        for i in tqdm(range(start+1,len(times)),initial=start,total=len(times)-1,
                      desc=name,unit='output',disable=not progress,leave=False):
            if cpu:
                for j in range((i-1)*sub,i*sub):x=P@x+src_dt*levels[j]
            else:graph.launch(stream)
            ys[i]=float(weights@x[-nz*nk:]);energy[i]=float(mass@x)/(nx*nz)
            if i%200==0 and i<len(times)-1:
                atomic(part,key=key,done=i,state=x if cpu else cp.asnumpy(x),ys=ys,energy=energy)
    # Trapezoidal discharge uses the coarser output clock, with the Euler endpoint correction.
    integrated=np.r_[0,np.cumsum((ys[1:]+ys[:-1])*CLOCK/2)]-dt*ys/2
    balance=max(abs(energy+ux.mean()*integrated))
    if not np.isfinite(ys).all() or balance>1e-4:raise ArithmeticError((name,balance))
    atomic(dst,key=key,g=ys,time=times,energy=energy,balance=balance,sub=sub,dt=dt,steps=n)
    part.unlink(missing_ok=True);return ys

def run(src,out):
    import cupy as cp
    from tqdm.auto import tqdm
    out.mkdir(exist_ok=True,parents=True);stamp=fingerprint(src)
    calibration=out/'calibration';calibration.mkdir(exist_ok=True)
    errors={}
    with np.load(src/'cpu_calibration.npz') as a:
        for port,k,key in [('tilt',-1,'tilt'),('direct',2,'direct')]:
            y=calculate(src,calibration,((64,32,16),4.,.6,port,k),stamp)
            errors[key]=float(np.max(abs(y-a[key])))
            if errors[key]>6e-5:raise ArithmeticError(('CPU/CUDA reference',key,errors[key]))
    jobs=plan()
    for job in tqdm(jobs,desc='Production',unit='case'):calculate(src,out,job,stamp)
    metrics=[];bands=[];ports=[]
    def read(job):return load_result(out/(tag(job)+'.npz'),stamp+'|'+tag(job)+'|CUDA')
    for job in jobs:
        shape,r,c,port,k=job;g=read(job)
        row=dict(case=tag(job),peak=max(abs(g)),peak_time=CLOCK*np.argmax(abs(g)),max_trace_error='')
        if port=='direct':
            sd,ell=DIRECT[k];pulse=read((shape,r,c,'tilt',-1))
            h=train(filtered(pulse,CLOCK,'box',sd),CLOCK,clock(.35))
            t=np.arange(len(g))*CLOCK
            ref=D*(np.interp(t,np.arange(len(h))*CLOCK,h,right=0)-np.interp(t-ell,np.arange(len(h))*CLOCK,h,left=0,right=0))
            row['max_trace_error']=max(abs(ref-g))
            if row['max_trace_error']>1e-4:raise ArithmeticError(('direct waveform',row))
        elif port=='spatial':
            single=(read((shape,r,c,'up',-1))-read((shape,r,c,'down',-1)))/np.sqrt(2)
            lag=(.3,.68125,1.1)[k];t=np.arange(len(g))*CLOCK
            ref=D*(single[:len(g)]-np.interp(t-lag,np.arange(len(single))*CLOCK,single,left=0))
            row['max_trace_error']=max(abs(ref-g))
            if row['max_trace_error']>1e-8:raise ArithmeticError(('spatial direct',row))
        elif port=='tilt':
            for sd in (0.,.06,.085,.095,.11,.12,.13,.14):
                for kind in ('box','exponential'):
                    h=train(filtered(g,CLOCK,kind,sd),CLOCK,clock(.35))
                    b=projection(h,CLOCK,FROZEN)
                    bands.append(dict(case=tag(job),kernel=kind,sd=sd,count=len(b),intervals=' '.join(f'{x:.8g} {z:.8g}' for x,z in b)))
        elif port=='up':
            z=read((shape,r,c,'down',-1))
            for first,x,y in [('up',g,z),('down',z,g)]:
                for delay in (0.,1.,2.,4.):
                    n=round(delay/CLOCK);h=(np.pad(x,(0,n))-np.pad(y,(n,0)))/np.sqrt(2)
                    ports.append(dict(case=tag(job),first=first,delay=delay,predicted=abs(delay+(np.argmax(y)-np.argmax(x))*CLOCK),
                                      observed=abs(np.argmax(h)-np.argmin(h))*CLOCK))
        metrics.append(row)
    save_csv(out/'summary.csv',metrics);save_csv(out/'bands.csv',bands);save_csv(out/'ports.csv',ports)
    device=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(device,bytes):device=device.decode()
    (out/'run.json').write_text(json.dumps(dict(device=device,cupy=cp.__version__,runtime=cp.cuda.runtime.runtimeGetVersion(),
                                                source_sha256=stamp,production_cases=len(jobs),cpu_trace_errors=errors),indent=2))
    target=out.parent/'PRFluids_Delay_GPU_results.zip';temp=target.with_suffix('.pending.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as arc:
        entries=[]
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in {'.npz','.csv','.json'} and not p.name.endswith('.resume.npz'):
                body=p.read_bytes();rel=str(p.relative_to(out));arc.writestr(rel,body);entries.append(hashlib.sha256(body).hexdigest()+'  '+rel)
        arc.writestr('SHA256SUMS.txt','\n'.join(entries)+'\n')
    with zipfile.ZipFile(temp) as a:
        if a.testzip():raise ValueError('bad archive')
    os.replace(temp,target)
    return target
