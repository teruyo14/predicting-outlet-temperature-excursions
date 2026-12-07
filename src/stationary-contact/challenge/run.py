import argparse, json,sys,os
from contextlib import contextmanager
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.signal import lfilter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import study
from design import ROOT,OUT,PR,LENGTH,DEPTH,key,sha
from projection import extrema
HERE=Path(__file__).resolve().parent
DEST=OUT/"challenge"
GROUPS=list(product([1.75,3.25],[15],[-4,4],[.4,1.2]))
def stem(cap):return "capacity"+str(cap)
@contextmanager
def panel(cap):
    # Pool tasks execute serially per process. Use the original locked integrators
    # with this wall heat capacity and a disjoint output directory for each c.
    prior=study.CAP,study.OUT
    study.CAP,study.OUT=cap,DEST/stem(cap)
    try:yield
    finally:study.CAP,study.OUT=prior
def filtered(t,signal,tau):
    if tau==0:return signal.copy()
    dt=t[1]-t[0];b=-np.expm1(-dt/tau); a=1-b; slope=1-tau*b/dt
    return lfilter([slope,b-slope],[1.,-a],signal,axis=0)
def forecast(group):
    a,re,r,cap=group; folder=DEST/stem(cap)/"predicted";folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    with panel(cap):
        for rc in (0.,.25):
            case=(a,re,r,rc);t,y=study.predict(case,48)
            if rc==0.:base=y.copy()
            first=filtered(t,base,rc*cap*DEPTH/(LENGTH/(re*PR)))
            path=folder/(key(case)+".npz")
            waves=dict(coupled=y,lowpass=first,perfect=base)
            np.savez_compressed(path,t=t,**waves)
            rows.append(dict(case=case,cap=cap,path=str(path.relative_to(ROOT)),sha=sha(path),scores={k:{n:extrema(t,v[:,i]) for i,n in enumerate(study.NAMES)} for k,v in waves.items()}))
    print(group,flush=True)
    return rows
def verify():
    primary,_=study.verify(); f=DEST/"lock.json";digest=sha(f)
    assert digest==(DEST/"lock.sha256").read_text().split()[0]
    doc=json.loads(f.read_text());assert doc["primary_lock"]==primary
    for fn,d in doc["files"].items():assert sha(ROOT/fn)==d
    for row in doc["rows"]:assert sha(ROOT/row["path"])==row["sha"]
    return digest,doc
def direct(arg):
    cap,job=arg
    with panel(cap):
        (study.OUT/"direct").mkdir(exist_ok=True)
        return study.direct(job)
def jobs(doc,digest):
    for row in doc["rows"]:
        case=tuple(row["case"]);grids=["coarse","medium"]+(["fine"] if case[-1] else [])
        for g,n in product(grids,study.NAMES):yield row["cap"],(case,g,n,None,digest)
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("stage",choices=["freeze","direct"]);cli.add_argument("--workers",type=int,default=5);args=cli.parse_args()
    if args.stage=="freeze":
        primary,_=study.verify();assert not (DEST/"lock.json").exists() and not list(DEST.glob("*/direct"))
        with ProcessPoolExecutor(args.workers) as p:rows=[r for group in p.map(forecast,GROUPS) for r in group]
        paths=[HERE/"protocol.md",HERE/"run.py"]
        with (DEST/"lock.json").open("x") as f:json.dump(dict(primary_lock=primary,files={str(p.relative_to(ROOT)):sha(p) for p in paths},rows=rows),f,indent=2)
        (DEST/"lock.sha256").write_text(sha(DEST/"lock.json")+"  lock.json\n")
        print("FROZEN",sha(DEST/"lock.json"),flush=True)
    else:
        digest,doc=verify();todo=list(jobs(doc,digest));study.compile_kernel()
        with ProcessPoolExecutor(args.workers) as pool:
            fs=[pool.submit(direct,j) for j in todo]
            for i,f in enumerate(as_completed(fs),1):print(i,len(todo),f.result(),flush=True)
