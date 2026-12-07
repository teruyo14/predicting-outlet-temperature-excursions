"""Resumable 512-history GPU confirmation; immutable forecasts, self-validating results."""
import argparse, hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
from gpu import *
from score import score
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def checked_copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+'.part')
    shutil.copyfile(src,tmp)
    if filehash(src)!=filehash(tmp):raise IOError('Checkpoint copy verification failed')
    tmp.replace(dest)
def valid(dest,identity,phases,lags):
    try:
        with np.load(dest,allow_pickle=False) as z:
            t=z['traces']
            if (str(z['run'])==identity and np.array_equal(z['phases'],phases) and np.array_equal(z['lags'],lags) and t.shape==(len(phases),END*SAMPLE+1) and np.isfinite(t).all() and str(z['data_sha'])==hashlib.sha256(t.tobytes()).hexdigest()):return t
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):pass
def run(storage,batch=4):
    import cupy as cp, scipy, platform
    from tqdm.auto import tqdm
    if batch<1 or batch>16:raise ValueError('BATCH must be in 1..16')
    doc,d=lock()
    source={p.name:sha(p) for p in sorted((ROOT/'code').iterdir()) if p.suffix in ('.py','.cu','.cpp')}
    ident=hashlib.sha256(json.dumps([source,d,sha(OUT/'discharge_lock.json'),GRIDS],sort_keys=True).encode()).hexdigest()
    cache=Path(storage)/ident[:16];cache.mkdir(parents=True,exist_ok=True)
    engine=Backend();delta=parity(engine);device=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(device,bytes):device=device.decode()
    meta=dict(run=ident,forecast_lock=d,secondary_lock=sha(OUT/'discharge_lock.json'),implementation=source,grids=GRIDS,device=device,
              python=platform.python_version(),cupy=cp.__version__,numpy=np.__version__,scipy=scipy.__version__,runtime=cp.cuda.runtime.runtimeGetVersion(),driver=cp.cuda.runtime.driverGetVersion(),parity_max_abs=delta)
    print(f'{device} | native C++ vs GPU absolute error {delta:.3g} | {cache}',flush=True)
    start=time.monotonic()
    with tqdm(total=512,desc='Direct histories (new and restored)',unit='history') as bar:
        for grid in ('gpu32','gpu48'):
            for row in doc['rows']:
                flow=tuple(row['flow']);tag=key(flow);bar.set_postfix_str(f'{grid} {tag}')
                phase=np.tile(np.arange(16),2);lags=np.r_[np.full(16,END+1.),LAGS[row['choice']['phase']]]
                refs=[];coeff=None
                # History-level checkpoints permit resuming with another batch size.
                for lo in range(0,32,batch):
                    indices=list(range(lo,min(32,lo+batch)));pend=[];arr={}
                    for i in indices:
                        target=cache/grid/tag/f'{i:02d}.npz';code=ident+'/'+grid+'/'+tag+'/'+str(i)
                        t=valid(target,code,phase[i:i+1],lags[i:i+1])
                        if t is None:pend.append(i)
                        else:arr[i]=t[0]
                    if pend:
                        if coeff is None:coeff=engine.prepared(coefficients(flow,grid))
                        trial=engine.traces(flow,grid,coeff,phase[pend],lags[pend])
                        for i,t in zip(pend,trial):
                            local=OUT/'temp'/'history.npz';code=ident+'/'+grid+'/'+tag+'/'+str(i)
                            atomic(local,run=code,phases=phase[i:i+1],lags=lags[i:i+1],traces=t[None],data_sha=hashlib.sha256(t.tobytes()).hexdigest(),device=device)
                            checked_copy(local,cache/grid/tag/f'{i:02d}.npz');arr[i]=t
                    refs.extend(arr[i] for i in indices);bar.update(len(indices))
                del coeff
                cp.get_default_memory_pool().free_all_blocks()
                refs=np.stack(refs);atomic(OUT/'reference'/grid/row['file'],steps=refs[:16],starts=np.arange(16),returns=refs[16:],lock=d)
    meta['session_seconds']=time.monotonic()-start;meta['histories']=512
    pp=OUT/'gpu_report';pp.mkdir(exist_ok=True)
    identity_errors={}
    for grid,low in [('gpu32','medium'),('gpu48','gpu32')]:
        for primary in [True,False]:
            s=score(grid,low,not primary,pp/(grid+('_primary' if primary else '_all')))
            identity_errors[grid]=s['applied']['max_sup']
    from first_arrival import analyse
    for grid in ('gpu32','gpu48'):analyse(grid,pp/(grid+'_all'))
    native_overlap=[]
    for case in sorted((OUT/'ties').glob('*.npz')):
        with np.load(case) as z:
            flow=tuple(z['flow'].tolist());phase=int(z['phase']);grid=str(z['grid'])
            with np.load(OUT/'reference'/grid/(key(flow)+'.npz')) as v:
                singles=v['steps'];waves=pulses(singles,flow[1],'phase')
            for lag,actual in zip(z['lags'],z['waves']):
                j=0 if lag>END else np.nonzero(LAGS==lag)[0].item()
                native_overlap.append(dict(flow=key(flow),grid=grid,phase=phase,lag=float(lag),max_abs=float(abs((singles[phase] if lag>END else waves[phase,j])-actual).max())))
    if len(native_overlap)!=20:raise ValueError('Missing native comparison cases')
    (pp/'native_overlap.json').write_text(json.dumps(native_overlap,indent=2))
    native_max=max(v['max_abs'] for v in native_overlap)
    validation=dict(identity_max_abs=identity_errors,native_overlap_max_abs=native_max,native_tolerance=3e-8,identity_tolerance=3e-9,passed=bool(native_max<=3e-8 and max(identity_errors.values())<=3e-9))
    (pp/'validation.json').write_text(json.dumps(validation,indent=2))
    if not validation['passed']:print('Numerical comparison outside tolerance; raw traces included for diagnosis.',flush=True)
    (pp/'environment.json').write_text(json.dumps(meta,indent=2))
    dest=Path(storage)/'Rotating_Duct_R72_GPU_Results.zip';local=OUT/'gpu_results.zip'
    pack_output(local,pp)
    checked_copy(local,dest);print('Complete:',dest,flush=True);return dest
def pack_output(local,pp):
    entries=[(p,'report/'+str(p.relative_to(pp))) for p in sorted(pp.rglob('*')) if p.is_file()]
    for grid in ('gpu32','gpu48'):
        for row in lock()[0]['rows']:
            p=OUT/'reference'/grid/row['file'];entries.append((p,'reference/'+grid+'/'+p.name))
    for name in ('lock.json','lock.sha256','discharge_lock.json','discharge_lock.sha256'):entries.append((OUT/name,name))
    with zipfile.ZipFile(local,'w',zipfile.ZIP_DEFLATED) as z:
        for p,n in entries:z.write(p,n)
        z.writestr('MANIFEST.sha256',''.join(filehash(p)+'  '+n+'\n' for p,n in entries))
    with zipfile.ZipFile(local) as z:
        if z.testzip() is not None:raise IOError('Invalid export archive')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--storage',type=Path,required=True);ap.add_argument('--batch',type=int,default=4)
    args=ap.parse_args();run(args.storage,args.batch)
