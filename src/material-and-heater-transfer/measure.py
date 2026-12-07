"""Endpoint-exact lags and near-peak widths on the piecewise-linear step history."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
D=2*np.sin(.55)
MARGINS=(.001,.002,.005,.01,.02,.04,.08)

def amplitude(g,q):
    """Global difference at a lag in sample units, with both ages in the record."""
    k=int(q)
    f=q-k
    if f<1e-14:
        return float(abs(g[k:]-g[:len(g)-k]).max())
    current=g[k:-1];n=len(current)
    return float(max(abs((1-f)*current+f*g[k+1:]-g[:n]).max(),
                     abs(g[k+1:]-(f*g[:n]+(1-f)*g[1:n+1])).max()))

def causal_peak(g,q):
    # The record starts at zero and continues at its final value. Both constant
    # outer pieces contribute, particularly after the first extreme has occurred.
    n=len(g)-1
    if q>=n:return max(abs(g).max(),abs(g[-1]-g).max())
    k=int(q)
    return max(amplitude(g,q),abs(g[:k+1]).max(),abs(g[-1]-g[n-k:]).max())

def measure(g,dt):
    imin,imax=int(g.argmin()),int(g.argmax());gap=abs(imax-imin)
    first,second=sorted((imin,imax))
    assert np.ptp(g)>0 and np.isfinite(g).all()
    delta=float(np.ptp(g))
    assert abs(amplitude(g,gap)-delta)<1e-13
    def curvature(i):
        x=dt*np.arange(-2,3)
        return abs(2*np.polyfit(x,g[i-2:i+3],2)[0])
    main_extremum=int(abs(g).argmax()); single=float(abs(g[main_extremum]))
    if first<2 or second>=len(g)-2:
        head=dict(t_min=imin*dt,t_max=imax*dt,gap=gap*dt,peak=D*delta,curv_min=np.nan,curv_max=np.nan,
                  single_peak=D*single,opening_margin=1-single/delta,endpoint=g[-1],threshold_exceeded=D*delta>.23,
                  interior_extrema=False)
        return head,[dict(margin=eps,left=np.nan,right=np.nan,width=np.nan,duration=np.nan,ratio=np.nan,
                          prediction=np.nan,bounded=None,error_percent=np.nan) for eps in MARGINS]
    a,b=curvature(imin),curvature(imax)
    ratio=(a+b)/np.sqrt(a*b)
    diff=np.abs(np.pad(g,(0,gap),mode="edge")-np.pad(g,(gap,0),mode="edge"))
    from functools import lru_cache
    peak=lru_cache(None)(lambda lag: causal_peak(g,lag))
    main_extremum=int(abs(g).argmax()); single=float(abs(g[main_extremum]))
    rows=[]
    for eps in MARGINS:
        level=(1-eps)*delta
        def cross(i):
            return i+(level-diff[i])/(diff[i+1]-diff[i])
        lo=second;hi=second
        while lo>0 and diff[lo]>level:lo-=1
        while hi+1<len(diff) and diff[hi]>level:hi+=1
        assert 0<=lo<second<hi and diff[lo]<=level and diff[hi]<=level
        duration=(cross(hi-1)-cross(lo))*dt
        def edge(sign):
            # Between consecutive knot lags the peak is a convex maximum of
            # affine candidates. Test each interval for an interior sublevel gap.
            lip=float(np.max(abs(np.diff(g))))
            i=gap
            while 0<i<len(g)-1:
                if sign==1 and i>=main_extremum and single>level:return np.inf
                j=i+sign; left,right=sorted((i,j))
                target=None
                if peak(j)<=level:target=j
                elif (peak(i)+peak(j)-lip)/2<=level:
                    sol=minimize_scalar(lambda z:causal_peak(g,z),bounds=(left,right),
                                        method='bounded',options={'xatol':1e-10})
                    if sol.fun<=level:target=sol.x
                if target is not None:
                    return brentq(lambda z:causal_peak(g,z)-level,*sorted((i,target)),xtol=1e-11)
                i=j
            if i==len(g)-1:return np.inf
            raise ArithmeticError('left crossing missing')
        left,right=edge(-1),edge(1);width=(right-left)*dt
        observed=width/duration
        rows.append(dict(margin=eps,left=left*dt,right=right*dt,width=width,duration=duration,
            ratio=observed,prediction=ratio,bounded=bool(np.isfinite(right)),error_percent=100*(ratio/observed-1) if np.isfinite(right) else np.nan))
    return dict(t_min=imin*dt,t_max=imax*dt,gap=gap*dt,peak=D*delta,curv_min=a,curv_max=b,
                single_peak=D*single,opening_margin=1-single/delta,endpoint=g[-1],threshold_exceeded=D*delta>.23,interior_extrema=True),rows

def table(root):
    cases=[];exact=[];checks=[]
    for f in sorted(root.glob('x*.npz')):
        with np.load(f) as z:
            g=z['g'];dt=float(z['dt'])
            info=dict(nx=int(z['grid'][0]),R=int(z['R']),c=float(z['c']),k=int(z['k']),split=float(z['split']),sub=int(z['sub']))
            head,rows=measure(g,dt)
            cases.append({**info,**head});exact.extend({**info,**row} for row in rows)
            if 'direct' in z:
                for lag,trace in zip(z['lags'],z['direct']):
                    shifted=np.r_[np.zeros(lag),g[:-lag]]
                    pred=D*(g-shifted)
                    checks.append({**info,'lag':lag*dt,'peak':float(abs(trace).max()),'maxerr':float(abs(trace-pred).max()),'at_alignment':bool(abs(lag*dt-head['gap'])<1e-12)})
    for name,data in [('cases',cases),('widths',exact),('direct',checks)]:
        if data:
            with (root.parent/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    return cases,exact,checks
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();table(a.results)
