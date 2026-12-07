"""Harmonic slab check of the actual reference interfacial conductance."""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from design import *
from reference import thermal_inputs

def layer(w,cap,k,thickness,chi):
    s=np.sqrt(1j*w*cap/(chi*k)); q=chi*k*s; z=s*thickness
    return np.array([[np.cosh(z),np.sinh(z)/q],[q*np.sinh(z),np.cosh(z)]])
def run():
    rows=[]; max_balance=0.
    for h,ns in [(12,3),(24,6),(48,12),(96,24)]:
        a,re,r=1.75,9,4; chi=LENGTH/(PR*re)
        for rc in CONTACTS:
            vec,_=thermal_inputs(a,re,r,CAP,CONDUCTIVITY,chi,2,h,ns,"full",48,LENGTH,DEPTH,rc)
            dy=np.r_[np.full(ns,DEPTH/ns),np.full(h,1/h)]
            c=np.r_[np.full(ns,CAP),np.ones(h)]
            conduct=np.r_[np.full(ns,CONDUCTIVITY),np.ones(h)]
            face=chi/(.5*dy[:-1]/conduct[:-1]+.5*dy[1:]/conduct[1:])
            interface=vec[1].reshape(-1,h+ns)[0,ns-1]*dy[ns-1]*CAP
            dual=vec[0].reshape(-1,h+ns)[0,ns]*dy[ns]
            max_balance=max(max_balance,abs(interface-dual))
            face[ns-1]=interface
            for w in (.25,1.,4.,16.):
                fluid=layer(w,1.,1.,1.,chi)
                M=layer(w,CAP,CONDUCTIVITY,DEPTH,chi)@np.array([[1,rc/chi],[0,1]])@fluid
                exact=fluid[1,1]/M[1,1]
                band=np.zeros((3,h+ns),complex);band[0,1:]=-face;band[2,:-1]=-face
                band[1]=1j*w*c*dy+np.r_[0,face]+np.r_[face,2*chi/dy[-1]]
                rhs=np.zeros(h+ns); rhs[0]=1.
                T=solve_banded((1,1),band,rhs)
                value=face[ns-1]*(T[ns-1]-T[ns])
                rows.append(dict(h=h,rc=rc,omega=w,re=value.real,im=value.imag,exact_re=exact.real,exact_im=exact.imag,relative_error=abs(value-exact)/abs(exact)))
    maxima=[max(v["relative_error"] for v in rows if v["h"]==h) for h in (12,24,48,96)]
    orders=np.log2(np.array(maxima[:-1])/maxima[1:])
    assert min(orders)>1.9 and max_balance<1e-12
    with (OUT/"slab.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    report=dict(max_relative_errors=maxima,observed_orders=orders.tolist(),max_conservation_error=max_balance)
    (OUT/"slab.json").write_text(json.dumps(report,indent=2)+"\n")
    print("harmonic flux check",report)
if __name__=="__main__":run()
