import argparse, ctypes, json, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from design import *
from projection import basis, extrema
from reference import compile_kernel, thermal_inputs

NAMES = ("full", "split")
GRIDS = {"coarse": (80,16,4,1), "medium": (120,24,6,2), "fine": (160,32,8,3)}
END = 6
def predict(case, rank):
    a, re, r, rc = case
    nx, dt, chi = 120, 1/160, LENGTH/(re*PR)
    with np.load(pathflow(a,re,r,32)) as f:
        speeds, L, b, w, K = basis(f["u"][0], f["v"], f["w"], CAP, CONDUCTIVITY, chi, 32, rank, True, LENGTH, DEPTH, rc)
    adv = sparse.diags([-.5*np.ones(nx-2), np.r_[2.5,np.full(nx-2,2.)], np.r_[-2.,np.full(nx-1,-1.5)]], [-2,-1,0])*nx
    lap = sparse.diags([np.ones(nx-1),np.r_[-1.,np.full(nx-2,-2.),-1.],np.ones(nx-1)],[-1,0,1])*nx**2
    op = sparse.kron(sparse.eye(nx),L,format="csc") + sparse.kron(adv,sparse.diags(speeds),format="csc") + sparse.kron(lap,K,format="csc")
    eye=sparse.eye(nx*rank,format="csc"); plus=eye+dt/2*op
    solve=splu(eye-dt/2*op,permc_spec="NATURAL").solve
    x=(np.arange(nx)+.5)/nx
    profile=np.column_stack((2*x-1,1-4*abs(x-.5)))
    profile/=np.sqrt(np.mean(profile**2,axis=0))
    forcing=dt*(profile[:,None,:]*b[None,:,None]).reshape(nx*rank,2)
    state=np.zeros_like(forcing); t=np.arange(END*160+1)*dt; y=np.zeros((len(t),2))
    for n in range(1,len(t)):
        state=solve(plus@state+forcing)
        y[n]=w@(1.5*state[-rank:]-.5*state[-2*rank:-rank])
    return t,y
def forecast(case):
    save={}; scores={}
    for rank in [24,48]:
        t,y=predict(case,rank); save[f"rank{rank}"]=y
        scores[str(rank)]={name:extrema(t,y[:,j]) for j,name in enumerate(NAMES)}
    path=OUT/"predicted"/(key(case)+".npz")
    np.savez_compressed(path,t=t,**save)
    print("forecast",key(case),flush=True)
    return dict(case=case,file=path.name,sha=sha(path),scores=scores)
def verify():
    path=OUT/"lock.json"; digest=sha(path)
    if digest!=(OUT/"lock.sha256").read_text().split()[0]: raise ValueError("lock digest")
    doc=json.loads(path.read_text())
    for file,expected in doc["files"].items():
        if sha(ROOT/file)!=expected: raise ValueError(file)
    for row in doc["predictions"]:
        if sha(OUT/"predicted"/row["file"])!=row["sha"]: raise ValueError(row["file"])
    return digest,doc
def freeze(workers):
    assert not (OUT/"lock.json").exists() and not (OUT/"direct").exists()
    (OUT/"predicted").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool: rows=list(pool.map(forecast,CASES))
    table={tuple(row["case"]):row["scores"]["48"] for row in rows}
    for row in rows:
        a,re,r,rc=row["case"]; base=table[a,re,r,0.]; delay=rc*CAP*DEPTH/(LENGTH/(re*PR))
        row["baselines"]={"perfect_tp":base["full"]["tp"],"lumped_tp":base["full"]["tp"]+delay,"common_lag":base["split"]["lag"],"common_ceiling":base["split"]["ceiling"]}
    paths=[ROOT/"protocol.md",*sorted((ROOT/"code").glob("*.py")),ROOT/"code/thermal.cpp",*sorted((OUT/"flows").glob("*.npz"))]
    lock=OUT/"lock.json"
    with lock.open("x") as f: json.dump(dict(files={str(p.relative_to(ROOT)):sha(p) for p in paths},predictions=rows),f,indent=2)
    (OUT/"lock.sha256").write_text(sha(lock)+"  lock.json\n")
    print("FROZEN",sha(lock),flush=True)
def direct(job):
    case,grid,name,lag,digest=job; a,re,r,rc=case; nx,h,ns,sub=GRIDS[grid]
    dest=OUT/"direct"/(key(case)+f"_{grid}_{name}.npz")
    if dest.exists():
        with np.load(dest) as f: assert str(f["lock"])==digest
        return dest.name
    vectors,div=thermal_inputs(a,re,r,CAP,CONDUCTIVITY,LENGTH/(re*PR),nx,h,ns,"full" if name=="full" else "split",48,LENGTH,DEPTH,rc)
    ptr=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS"); fn=ctypes.CDLL(str(compile_kernel())).response
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_double]+[ptr]*10;fn.restype=None
    end=8 if grid=="fine" else END
    y=np.zeros(end*120+1); cmd=np.ones(end*120*sub); dt=1/(120*sub)
    actual=np.nan
    if lag is not None:
        switch=round(lag/dt); cmd[switch:]=0; actual=switch*dt
    fn(nx,round(a*h),h+ns,len(y)-1,sub,2,dt,*vectors,cmd,y)
    assert np.isfinite(y).all()
    tmp=dest.with_suffix(".tmp.npz");np.savez_compressed(tmp,t=np.arange(len(y))/120,y=y,lock=digest,lag=actual,div=div);tmp.replace(dest)
    return dest.name
def jobs(doc,digest):
    for row in doc["predictions"]:
        case=tuple(row["case"]);a,re,r,rc=case
        levels=["coarse","medium"]
        if (a,re) in [(1.75,9),(3.25,15)] and rc in [0,.5]:levels.append("fine")
        for grid,name in product(levels,NAMES):yield case,grid,name,None,digest
        if rc==.5:yield case,"medium","return",row["scores"]["48"]["split"]["lag"],digest
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("mode",choices=["freeze","direct","check"]);cli.add_argument("--workers",type=int,default=4);args=cli.parse_args()
    if args.mode=="freeze":freeze(args.workers)
    else:
        digest,doc=verify()
        if args.mode=="direct":
            todo=list(jobs(doc,digest));(OUT/"direct").mkdir(exist_ok=True);compile_kernel()
            with ProcessPoolExecutor(args.workers) as pool:
                tasks=[pool.submit(direct,job) for job in todo]
                for i,f in enumerate(as_completed(tasks),1):print(i,len(todo),f.result(),flush=True)
        else:print("verified",digest)
