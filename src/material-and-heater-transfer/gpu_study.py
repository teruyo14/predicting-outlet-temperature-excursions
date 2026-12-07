"""GPU production driver with restartable, content-versioned results."""
import argparse,csv,hashlib,itertools,json,os,platform,time,zipfile
from pathlib import Path
import numpy as np
from experiment import HERE,case_path,integrate
from device import gpu_step
from preflight import run
from measure import table
from predict import score

def configuration():
    return list(itertools.product((128,192),(-4,0,4),(.3,.9,1.5),(5,10,20,40),(.25,.375,.5,.625,.75)))

def start(out):
    import cupy as cp
    from tqdm.auto import tqdm
    cases=configuration()
    def corner(x):
        nx,r,c,k,f=x
        return nx==192 and c==.9 and (k,f) in ((5,.25),(40,.75))
    jobs=[(x,2,corner(x)) for x in cases]+[(x,4,False) for x in cases if corner(x)]
    fingerprint=hashlib.sha256()
    for file in sorted(p for p in HERE.iterdir() if p.suffix in ('.py','.cpp','.cu','.npz')):
        fingerprint.update(file.name.encode());fingerprint.update(file.read_bytes())
    sig=fingerprint.hexdigest()
    out.mkdir(parents=True,exist_ok=True);dst=out/'results';dst.mkdir(exist_ok=True)
    def write(path,data):
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
    stamp=out/'study.json'
    if stamp.exists() and json.loads(stamp.read_text())['source_sha256']!=sig:
        raise RuntimeError('Checkpoint and notebook source differ. Select a fresh output directory.')
    if not stamp.exists() and any(dst.glob('*.npz')):raise RuntimeError('Results present without a study identity')
    err=run('cuda')
    device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    if isinstance(device,bytes):device=device.decode()
    info=dict(source_sha256=sig,gpu=device,cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        python=platform.python_version(),preflight_max_absolute_error=err,physical_cases_per_grid=180,
        steps=360,extra_step_integrations=6,direct_reversals=12,finalized=False)
    write(stamp,info);start=time.monotonic()
    def pack():
        dest=out/'PRFluids_Transport_GPU_Results.zip';tmp=dest.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file() and p.suffix in ('.npz','.csv','.json'):z.write(p,p.relative_to(out))
        tmp.replace(dest)
        return dest
    completed=0
    try:
        bar=tqdm(jobs,desc='3-D transport cases',unit='case')
        for x,sub,check in bar:
            status=integrate(dst,x,gpu_step,sub,check)
            completed+=1;bar.set_postfix(grid=x[0],R=x[1],status=status)
            if completed%12==0:
                write(out/'progress.json',dict(complete=completed,total=len(jobs),elapsed_s=time.monotonic()-start))
                pack()
    except (KeyboardInterrupt,Exception):
        pack();raise
    cases_out,widths,direct=table(dst)
    if not (len(cases_out)==366 and len(widths)==2562 and len(direct)==12):raise ValueError('incomplete matrix')
    if max(r['maxerr'] for r in direct)>5e-9:raise ValueError('direct reversal disagrees')
    def get(nx,r,c,k,f,sub=2):
        with np.load(case_path(dst,nx,r,c,k,f,sub)) as d:return d['g'],float(d['dt'])
    rows=[]
    for nx,r,c,k,f in cases:
        if nx!=192:continue
        full,dt=get(nx,r,c,k,f);sources={'coarse_grid':get(128,r,c,k,f)[0]}
        if k in (10,20):
            u=np.log(k/5)/np.log(8)
            a,b=[get(192,r,c,j,f)[0] for j in (5,40)]
            sources.update(log_interpolation=(1-u)*a+u*b,nearest_endpoint=a if u<.5 else b)
        if corner((nx,r,c,k,f)):sources['half_time_step']=get(nx,r,c,k,f,4)[0]
        for method,guess in sources.items():
            rows.append(dict(method=method,R=r,c=c,k=k,split=f,**score(full,guess,dt)))
    with (out/'gpu_predictions.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    info.update(finalized=True,elapsed_s=time.monotonic()-start,records=len(cases_out),
                max_direct_error=max(r['maxerr'] for r in direct));write(stamp,info)
    return pack()
if __name__=='__main__':
    r=argparse.ArgumentParser();r.add_argument('output',type=Path);a=r.parse_args();print(start(a.output))
