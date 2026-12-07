from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import forecast,reference
from design import *
from concurrent.futures import ProcessPoolExecutor,as_completed
SH=ROOT/'shapes'
NAMES=['quarter','threequarter','cosine']
def shape(x,name):
    if name=='cosine':return -np.sqrt(2)*np.cos(2*np.pi*x)
    f={'quarter':.25,'threequarter':.75}[name]
    up=np.sqrt(3/(2*f))*(2*x/f-1)
    down=-np.sqrt(3/(2*(1-f)))*(2*(x-f)/(1-f)-1)
    return np.where(x<f,up,np.where(x>f,down,(up+down)/2))
def forecast_job(item):
    i,sign,name=item;case=cases()[i];a,re,r,c,k,alpha,_=case
    standard=forecast.profiles;forecast.profiles=lambda x:np.stack([standard(x)[:,0],shape(x,name)],axis=1)
    try:
        with np.load(pathflow(a,re,r*sign,32)) as z:t,y=forecast.trace(z['u'][0],z['v'],z['w'],c,k,alpha,32,32)
    finally:forecast.profiles=standard
    p=SH/'predicted'/(key(case)+f'_{sign:+d}_{name}.npz')
    np.savez_compressed(p,t=t,y=y[:,1])
    return dict(i=i,case=key(case),sign=sign,profile=name,path=p.name,sha=sha(p),**forecast.extrema(t,y[:,1]))
def directs(item):
    i,s,name,grid,lock=item;case=cases()[i];base=reference.thermal_inputs
    out=SH/'direct'
    def inputs(a,re,r,c,k,alpha,nx,h,ns,profile,hm=40):
        arrays,div=base(a,re,r,c,k,alpha,nx,h,ns,'split',hm)
        pat=shape((np.arange(nx)+.5)/nx,profile)
        if profile=='cosine':pat*=np.sinc(1/nx)
        # The whole heater has unit discrete RMS; each ramp has zero integral.
        if profile!='cosine':
            f=.25 if name=='quarter' else .75;j=round(f*nx)
            pat[:j]/=np.sqrt(2*np.dot(pat[:j],pat[:j])/nx)
            pat[j:]/=np.sqrt(2*np.dot(pat[j:],pat[j:])/nx)
        assert abs(pat.mean())<1e-13
        arrays[6].reshape(round(a*h),h+ns,nx)[:,0,:]=pat/(c*.2/ns)
        return arrays,div
    try:
        reference.thermal_inputs=inputs
        return reference.direct((case,s,name,grid,None),lock,directory=out)
    finally:reference.thermal_inputs=base
def execute(mode):
    lock,doc=reference.check()
    items=[(i,s,n) for i in [0,15] for s in [-1,1] for n in NAMES]
    f=SH/'prediction_lock.json'
    if mode=='freeze':
        assert not f.exists() and not (SH/'direct').exists()
        (SH/'predicted').mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as p:rows=list(p.map(forecast_job,items))
        with f.open('x') as t:json.dump(dict(parent=lock,rows=rows,protocol=sha(SH/'protocol.md'),script=sha(Path(__file__))),t,indent=2);t.write('\n')
        (SH/'prediction_lock.sha256').write_text(sha(f)+'  prediction_lock.json\n');print('FROZEN',sha(f))
    elif mode=='direct':
        j=json.loads(f.read_text());assert j['parent']==lock and j['script']==sha(Path(__file__)) and j['protocol']==sha(SH/'protocol.md')
        assert sha(f)==(SH/'prediction_lock.sha256').read_text().split()[0]
        for r in j['rows']:assert sha(SH/'predicted'/r['path'])==r['sha']
        (SH/'direct').mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as p:
            cases2=[(*item,g,sha(f)) for item in items for g in ['coarse','medium']]
            for i,job in enumerate(as_completed([p.submit(directs,x) for x in cases2]),1):print(f'{i}/{len(cases2)} {job.result()}',flush=True)
    else:raise ValueError(mode)
if __name__=='__main__':execute(sys.argv[1])

