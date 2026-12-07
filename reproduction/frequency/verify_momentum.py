"""Rectangular-duct harmonic transfer at zero rotation, an independent pressure-to-flow check."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/"code"))

def transfer(width,re,omega,terms):
    odd=np.arange(1,2*terms,2,dtype=float)
    y,z=odd[:,None],odd[None,:]
    weight=64/(np.pi**4*y*y*z*z)
    return np.sum(weight/(np.pi**2*(y*y+z*z/width**2)/re+1j*omega))

def check(width,re,k,h,folder):
    cache=folder/"cache"/f"W{width}-Re{re}-F{k}-H{h}";cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(R74_CACHE=str(cache),R74_RE=str(re),R74_EPS=".45",R74_HARM=".35")
    from orbit import orbit,conductance,LAM
    nt=128 if h==16 else 256
    with np.load(orbit((width,1/k,0),h,nt)) as ar:q=ar["u"].mean((1,2))
    phase=2*np.pi*np.arange(nt)/nt
    g0=1/(re*conductance(width))
    rows=[]
    for harmonic in (1,2):
        omega=2*np.pi*k*harmonic/LAM
        forcing=g0*.45*(1 if harmonic==1 else .35*np.exp(1j*np.pi/3))
        direct=2*np.mean(q*np.exp(-1j*harmonic*phase))/forcing
        exact=transfer(width,re,omega,300)
        convergence=abs(transfer(width,re,omega,150)/exact-1)
        rows.append(dict(width=width,re=re,period=1/k,cells_per_height=h,steps_per_cycle=nt,harmonic=harmonic,
                         numerical_gain=abs(direct),analytical_gain=abs(exact),relative_amplitude_error=abs(abs(direct/exact)-1),
                         phase_error_degrees=np.angle(direct/exact,deg=True),series_relative_change=convergence))
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--job",nargs=4,type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.job:print(json.dumps(check(*a.job,a.output)))
    else:
        rows=[]
        for w,r,k in [(2,9,2),(4,15,8)]:
            for h in (16,32):
                result=subprocess.check_output([sys.executable,__file__,str(a.output),"--job",*map(str,(w,r,k,h))],text=True)
                rows.extend(json.loads(result.splitlines()[-1]));print("Analytic comparison completed",w,r,k,h,flush=True)
        with (a.output/"harmonic_verification.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
