"""A bounded-time prescribed plug-flow counterexample to shifting one stationary response."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import brentq
OUT=Path(__file__).resolve().parents[1]/'results'
OMEGA=2*np.pi/1.4
def exact(t,start,eps,phi):
    def displacement(x,s):return x-s+eps/OMEGA*(np.sin(OMEGA*x+phi)-np.sin(OMEGA*s+phi))
    def value(x):
        if x<=start:return 0.
        b=start if displacement(x,start)<=1 else brentq(lambda s:displacement(x,s)-1,start,x)
        h=x-b
        return h-h*h-2*eps/OMEGA*(h*np.sin(OMEGA*x+phi)-(np.cos(OMEGA*b+phi)-np.cos(OMEGA*x+phi))/OMEGA)
    return np.array([value(v) for v in t])
def finite(t,lag,eps,phi,n):
    q=2*(np.arange(n)+.5)/n-1;u=np.zeros(n);y=np.zeros(len(t));delta=t[1]-t[0]
    sub=int(np.ceil(delta*n*(1+eps)/.45));dt=delta/sub;f=np.zeros(n+1)
    def rhs(state,time,heater):
        f[1]=2*state[0];f[2:]=1.5*state[1:]-.5*state[:-1]
        return -(1+eps*np.cos(OMEGA*time+phi))*n*np.diff(f)+heater*q
    for j in range(len(t)-1):
        on=t[j]+delta/2<lag
        for k in range(sub):
            tau=t[j]+k*dt;ystar=u+dt*rhs(u,tau,on)
            u=.5*(u+ystar+dt*rhs(ystar,tau+dt,on))
        y[j+1]=1.5*u[-1]-.5*u[-2]
    return y
def main():
    t=np.arange(501)/200;data=[];series={};examples=[]
    for eps in (0.,.35):
        for p in ([0] if eps==0 else range(4)):
            phi=p*np.pi/2;step=exact(t,0,eps,phi)
            for l in (.25,.5,.75):
                exactpulse=step-exact(t,l,eps,phi)
                shift=step-exact(t-l,0,eps,phi)
                shifted_phase=step-exact(t-l,0,eps,phi+OMEGA*l)
                assert np.max(abs(exactpulse-shifted_phase))<1e-12
                nc=[finite(t,l,eps,phi,n) for n in (128,256,512)]
                er=[max(abs(z-exactpulse)) for z in nc]
                row=dict(epsilon=eps,phase_quarters=p,lag=l,exact_peak=max(abs(exactpulse)),shifted_peak=max(abs(shift)),frozen_linf=max(abs(shift-exactpulse)),fv128=er[0],fv256=er[1],fv512=er[2])
                data.append(row);series[f'e{eps:g}_p{p}_d{l}']=np.stack((exactpulse,shift,nc[-1]))
    with (OUT/'pulsatile.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    np.savez_compressed(OUT/'pulsatile.npz',t=t,**series)
    active=[a for a in data if a['epsilon']];sel=max(active,key=lambda v:v['frozen_linf'])
    stats=dict(example=sel,max_stationary=max(v['frozen_linf'] for v in data if v['epsilon']==0),max_fv512=max(v['fv512'] for v in data),range_linf=[min(v['frozen_linf'] for v in active),max(v['frozen_linf'] for v in active)])
    (OUT/'pulsatile.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':main()
