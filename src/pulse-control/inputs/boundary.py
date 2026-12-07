"""Package and run the two new meshes for the long-return threshold."""
from pathlib import Path
import csv,hashlib,json,sys,zipfile
import numpy as np
from boundary_cuda import calculate,tag,fingerprint,atomic
from delay_response import D,clock,train,FROZEN,projection
DT=.00625
NEW=((176,128,64),(192,144,72))
def expected(pulse,time):
    h=train(pulse,DT,clock(.35));x=np.arange(len(h))*DT
    return D*(np.interp(time,x,h,left=0,right=0)-np.interp(time-12.35,x,h,left=0,right=0))
def run(src,out,grids=NEW,cpu=False):
    from tqdm.auto import tqdm
    src,out=Path(src),Path(out);out.mkdir(parents=True,exist_ok=True)
    stamp=fingerprint(src);rows=[];specs=[]
    for g in grids:specs.extend([(g,-4.,.3,p,-1) for p in ('tilt','remote')])
    for spec in tqdm(specs,desc='Thermal histories',unit='case',disable=cpu):
        gr,r,c,p,k=spec
        calculate(src,out,spec,stamp,cpu=cpu,progress=not cpu)
        if p=='tilt':continue
        with np.load(out/(tag((gr,r,c,'tilt',-1))+'.npz')) as f:g=f['g'].copy()
        with np.load(out/(tag(spec)+'.npz')) as f:t=f['time'];direct=f['g']
        pred=expected(g,t);err=float(np.max(abs(pred-direct)));window=(t>=16.35)&(t<=17.5)
        # In the continuum-limit experiment the embedded pulse record is zero-extended at 10 t0.
        # Preserve diagnostics on coarse smoke grids, where the pulse tail may last longer.
        if not cpu and gr in NEW and err>3e-5:raise ArithmeticError(('direct comparison',gr,err))
        peak=float(abs(direct[window]).max());j=np.flatnonzero(window)[np.argmax(abs(direct[window]))]
        h=train(g,DT,clock(.35))
        bands=projection(h,DT,FROZEN)
        rows.append(dict(grid='x'.join(map(str,gr)),limit=FROZEN,peak_g=max(g),peak_direct_local=peak,
                    time_peak=t[j],margin=peak-FROZEN,max_wave_error=err,tail=g[-1],intervals=json.dumps(bands)))
    import platform
    device='CPU smoke'
    if not cpu:
        import cupy as cp
        device=cp.cuda.runtime.getDeviceProperties(0)['name']
        if isinstance(device,bytes):device=device.decode()
    (out/'run.json').write_text(json.dumps(dict(device=device,source_sha256=stamp,grids=grids,production_cases=len(specs),
                                        direct_window=[16.35,17.5],flow='fixed previous D3Q27 h64',python=platform.python_version()),indent=2))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    members=[out/(tag(s)+'.npz') for s in specs]
    members.extend(out/(tag(s)+f'_frame_{n}.npz') for s in specs if s[3]=='remote' for n in (2696,2706,2716))
    members.extend([out/'run.json',out/'summary.csv'])
    target=out.parent/'PRFluids_LongInterval_GPU_results.zip'
    with zipfile.ZipFile(target.with_suffix('.writing'), 'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        sums=[]
        for p in members:
            z.write(p,p.name);sums.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name)
        z.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
    target.with_suffix('.writing').replace(target)
    return target
