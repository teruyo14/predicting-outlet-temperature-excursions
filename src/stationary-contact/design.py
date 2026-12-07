from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import hashlib, json, os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
D = 2*np.sin(0.55)
LENGTH, DEPTH, CAP, CONDUCTIVITY, PR = 40., .2, .8, 20., 20.
FLOWS = list(product([1.75, 3.25], [9, 15], [-4, 4]))
CONTACTS = (0., .10, .50)
CASES = [(*flow, rc) for flow in FLOWS for rc in CONTACTS]
def key(case):
    a, re, r, rc = case
    return f"A{a:g}_Re{re}_R{r:+d}_rc{rc:g}"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def pathflow(a, re, r, h):
    return OUT / "flows" / f"A{a:g}_Re{re}_R{r:+d}_h{h}.npz"
def make_flow(args):
    from mac import solve
    a, re, r, h = args
    p = pathflow(*args)
    if p.exists(): return
    u,v,w,meta = solve(h,r,a,re)
    np.savez_compressed(p,u=u,v=v,w=w,meta=json.dumps(meta))
    print(p.name,flush=True)
if __name__ == "__main__":
    (OUT/"flows").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS",4))) as pool:
        list(pool.map(make_flow,[(*f,h) for f in FLOWS for h in [32,48]]))
