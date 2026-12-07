"""Fixed forecasts and independently imposed rectangular heater commands for short-period flows."""
import argparse
from contextlib import contextmanager
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"code"))
PHASES=16
SAMPLE=128
END=4
BASE=np.array([.25,.375,.5,.625,.75,.875,1,1.25,1.5])
OFFSETS=np.array([0,3,7,11,0,1,5,9,13])
def conditions():
    cases=[]
    for a,re,r,k,b in product((2,4),(9,15),(-4,4),(2,4,8),(0.,.35)):
        key=f"W{a}_Re{re}_R{r:+d}_F{k}_B{round(100*b):02d}"
        fine=((a==4)^(re==15)^(r>0)^(b>0)^(k==4))==0
        cases.append(dict(key=key,width=a,re=re,rotation=r,frequency=k,harmonic=b,fine=fine))
    return cases
CASES={c["key"]:c for c in conditions()}
def lags(c):return BASE+OFFSETS/(16*c["frequency"])
def atomic(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**arrays);temp.replace(path)
def configure(c,cache):
    folder=cache/c["key"];folder.mkdir(parents=True,exist_ok=True)
    os.environ.update(R74_CACHE=str(folder),R74_RE=str(c["re"]),R74_EPS=".45",R74_HARM=str(c["harmonic"]))
    import predict,reference,gpu
    for mod in (predict,reference,gpu):
        mod.END=END;mod.SAMPLE=SAMPLE
    predict.LAGS=lags(c)
    return c["width"],1/c["frequency"],c["rotation"]
def forecast(c,cache,out):
    from unittest.mock import patch
    flow=configure(c,cache)
    import predict
    from modal_advance import integrate
    path=predict.orbit(flow,16,128)
    with np.load(path) as ar:
        u=ar["u"];q=u.mean((1,2));avg=u.mean(0)/q.mean()
        shape=np.linalg.norm((u/q[:,None,None]-avg).reshape(len(q),-1),axis=1)/np.linalg.norm(avg)
    ys={}
    with patch.object(predict,"path",return_value=path):
        for rank in (32,64):
            basis=predict.modes(flow,rank)
            ys[f"phase{rank}"]=integrate(flow,basis)
            if rank==32:
                lam,ds,source,U,C,W=basis; scale=(q/q.mean())[:,None,None]
                fixed=(lam,ds,source,scale*U.mean(0),scale*C.mean(0),np.broadcast_to(np.average(W,axis=0,weights=q),W.shape))
                ys["discharge"]=integrate(flow,fixed)
    for y in ys.values(): assert y.shape==(16,END*SAMPLE+1) and np.isfinite(y).all()
    atomic(out/(c["key"]+".npz"),**ys,q=q,profile_deviation=shape,lags=lags(c),womersley=np.sqrt(2*np.pi*c["re"]*c["frequency"]/20))
def valid(file,phase,commands,key,h):
    if not file.exists():return False
    from zipfile import BadZipFile
    try:
        with np.load(file) as ar:
            return (str(ar['study'])=="short-period-v1" and str(ar['case'])==key and int(ar['height'])==h
                    and int(ar['phase'])==phase and np.array_equal(ar['commands'],commands)
                    and ar['y'].shape==(len(commands),END*SAMPLE+1) and np.isfinite(ar['y']).all())
    except (OSError,ValueError,KeyError,EOFError,BadZipFile):
        return False
def run_case(c,cache,out,h,replay,batch,smoke):
    flow=configure(c,cache)
    from gpu import Backend
    import reference
    k=c["frequency"]
    grid=f"height{h}"
    blocks=max(SAMPLE,(32 if h<=32 else 64)*k)
    steps=max((256 if h<=24 else 384 if h==32 else 768),blocks*3)
    steps=blocks*int(np.ceil(steps/blocks))
    reference.GRIDS[grid]=(h,5*h,h//4,h,96 if h<=24 else 128 if h==32 else 192,blocks,steps)
    commands=np.r_[END+1,lags(c)]
    dest=out/("smoke" if smoke else f"h{h}")/c["key"];dest.mkdir(parents=True,exist_ok=True)
    phases=[3] if smoke else range(PHASES)
    todo=[i for i in phases if not valid(dest/f"phase{i:02d}.npz",i,commands,c["key"],h)]
    if not todo:return
    engine=Backend(replay);cf=reference.coefficients(flow,grid);device=engine.prepared(cf)
    for i in todo:
        start=time.monotonic(); records=[];j=0
        while j<len(commands):
            n=min(batch,len(commands)-j)
            try: records.append(engine.traces(flow,grid,device,[i]*n,commands[j:j+n]))
            except MemoryError:
                if n==1 or replay:raise
                batch=max(1,n//2);engine.xp.get_default_memory_pool().free_all_blocks();continue
            j+=n
        y=np.concatenate(records);parity=np.nan
        if smoke or (i==0 and c['key']==next(iter(CASES))):
            native=reference.cpu_trace(flow,grid,cf,i,commands[5])
            parity=abs(y[5]-native).max()
            if parity>3e-10: raise ValueError(f"CPU/CUDA parity {parity}")
        atomic(dest/f"phase{i:02d}.npz",study="short-period-v1",case=c["key"],height=h,phase=i,y=y,commands=commands,parity=parity)
        print(f"{c['key']} | H/{h} | phase {i+1:02d}/16 | {len(y)} traces saved | {time.monotonic()-start:.1f} s",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["freeze","direct","smoke","worker","predict"])
    p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--case",choices=CASES);p.add_argument("--height",type=int,default=32);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--replay",action="store_true");p.add_argument("--smoke",action="store_true");p.add_argument("--workers",type=int,default=2)
    a=p.parse_args();out=a.output.resolve();cache=a.cache.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.action=="predict":forecast(CASES[a.case],cache,out);return
    if a.action=="worker":run_case(CASES[a.case],cache,out,a.height,a.replay,a.batch,a.smoke);return
    def run(action,k,h,smoke=False):
        cmd=[sys.executable,__file__,action,"--case",k,"--height",str(h),"--batch",str(a.batch),"--cache",str(cache),"--output",str(out)]
        subprocess.run(cmd+(["--replay"] if a.replay else [])+(["--smoke"] if smoke else []),check=True)
    if a.action=="freeze":
        if (out/"predictions.json").exists():raise FileExistsError("Predictions already frozen; use a fresh directory to regenerate.")
        from concurrent.futures import ThreadPoolExecutor
        def task(key):run("predict",key,0);print("Forecast complete",key,flush=True)
        with ThreadPoolExecutor(a.workers) as pool:list(pool.map(task,CASES))
        (out/"predictions.json").write_text(json.dumps(list(CASES.values()),indent=2))
    elif a.action=="smoke":
        run("worker","W2_Re9_R-4_F8_B35",12,True)
    else:
        frozen=HERE/"forecasts"
        if json.loads((frozen/"predictions.json").read_text())!=list(CASES.values()):raise ValueError("Forecast manifest mismatch")
        for k,c in CASES.items():
            with np.load(frozen/(k+".npz")) as ar:
                assert all(ar[m].shape==(16,END*SAMPLE+1) and np.isfinite(ar[m]).all() for m in ("phase32","phase64","discharge"))
                np.testing.assert_array_equal(ar["lags"],lags(c))
        jobs=[(k,h) for h in [32,48] for k,c in CASES.items() if h==32 or c["fine"]]
        for j,(key,h) in enumerate(jobs,1):
            print(f"Flow/grid {j}/{len(jobs)} | {key} | {h} cells per H",flush=True);run("worker",key,h)
if __name__=="__main__":main()
