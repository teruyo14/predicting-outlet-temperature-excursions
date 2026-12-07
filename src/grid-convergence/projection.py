from pathlib import Path
import numpy as np,json
from scipy.optimize import minimize
from parity_basis import basis,outlet_weights
from design import ROOT,OUT
def check():
 rows=[]
 for f in sorted((ROOT/'inputs').glob('A*_h32.npz')):
    with np.load(f) as z:u=z['u'][0];v=z['v'];w=z['w']
    nz,h=u.shape;dz=1/h;A=nz*dz
    for b in [.1,.4]:
      c=.8;s,l,src,obs,K=basis(u,v,w,c,20,.2,h,1,0,50,b)
      gain=float(obs[0]*src[0]/s[0]);norm=1/np.sqrt(A*(1+c*b))
      err=max(abs(gain-1/u.mean()),abs(abs(src[0])*np.sqrt(dz)-A*norm),abs(abs(obs[0])/np.sqrt(dz)-norm))
      # Reflection partners evaluated from full-span discrete output vectors.
      mode=np.sqrt(2)*np.cos(np.pi*(np.arange(nz)+.5)/nz)[:,None]*(.5+np.arange(h)[None,:]/h)
      half=((2*u[:nz//2]*mode[:nz//2]).sum()/u.sum())
      contrast=(outlet_weights(u,1)*mode).sum()
      rows.append(dict(A=A,depth=b,constant_error=err,odd_half_error=abs(contrast-half),bulk_odd_error=abs((mode*u).sum()/u.sum())))
 assert max(max(r[k] for k in ['constant_error','odd_half_error','bulk_odd_error']) for r in rows)<5e-10
 # Compare direct convolution of two local quadratics with independent, unequal delays and exact moments.
 s2,s5=4.,16.35;p2,p5=.71,.91;mu2,mu5=.13,.31;tp2,tp5=.48,.73;k2,k5=1.1,2.3;a,b=5/6,1.;t2=np.array([.03,.23]);t5=np.array([.11,.51]);var2=np.var(t2);var5=np.var(t5)
 q=lambda p,k,x,delays:p-.5*k*np.mean((x-delays)**2)
 def neg(z):
    t,lag=z
    return -(a*q(p2,k2,t-lag-s2-tp2,t2)+b*q(p5,k5,t-s5-tp5,t5))
 pred=np.array([s5+tp5+mu5,s5+tp5-s2-tp2+mu5-mu2])
 v=minimize(neg,pred+[.3,-.35],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-15})
 assert max(abs(v.x-pred))<1e-6 and abs(-v.fun-(a*p2+b*p5-.5*(a*k2*var2+b*k5*var5)))<1e-13
 report=dict(projection=rows,lag=pred[1],numerical_lag=v.x[1],amplitude_error=abs(-v.fun+neg(pred)))
 (OUT/'projection.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':check()

