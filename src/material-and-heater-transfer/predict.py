"""Fixed predictions. Anchor conductivities 5 and 40, evaluate interior 10 and 20."""
import csv
from pathlib import Path
import numpy as np
from experiment import D,case_path
from measure import causal_peak

def score(target,guess,dt):
    obs=float(D*np.ptp(target));estimate=float(D*np.ptp(guess))
    gap=abs(int(np.argmax(guess))-int(np.argmin(guess)))
    true=abs(int(target.argmax())-int(target.argmin()))
    err=float(abs(target-guess).max())
    bound=2*D*err
    assert abs(estimate-obs)<=bound+1e-12
    achieved=D*causal_peak(target,gap)
    return dict(peak=obs,pred_peak=estimate,attained=achieved,gap=dt*true,pred_gap=dt*gap,
                abs_gap_error=dt*abs(true-gap),relative_peak_error_pct=100*abs(estimate/obs-1),
                regret_pct=100*(1-achieved/obs),peak_class_correct=(obs>.23)==(estimate>.23),
                uniform_error=err,amplitude_error_bound=bound)
def predictions(root):
    from itertools import product
    rows=[]
    for r,c,k,f in product((-4,0,4),(.3,.9),(5,10,20,40),(.25,.5,.75)):
        def load(nx,conductivity):
            with np.load(case_path(root,nx,r,c,conductivity,f,2)) as a:return a['g'],float(a['dt'])
        true,dt=load(96,k);coarse=load(64,k)[0]
        sources={'coarse_grid':coarse}
        if k in (10,20):
            x=np.log(k/5)/np.log(8)
            lo,high=[load(96,j)[0] for j in (5,40)]
            sources.update(log_interpolation=(1-x)*lo+x*high,nearest_endpoint=lo if x<.5 else high)
        for name,guess in sources.items():
            rows.append(dict(method=name,R=r,c=c,k=k,split=f,**score(true,guess,dt)))
    with (root.parent/'predictions.csv').open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows
if __name__=='__main__':
    import sys
    predictions(Path(sys.argv[1]))
