"""Post-process solutions on two interleaved factor-two refinement triples."""
from pathlib import Path
import json,csv,numpy as np
from scipy.optimize import brentq,least_squares
from forecast import extrema
from design import OUT,D
def band(t,y,B):
 q=extrema(t,y);ix=np.argmax(y);jx=np.argmin(y);l=abs(t[ix]-t[jx]);P=D*np.ptp(y)
 if P<=B:return None
 n=len(y);dt=t[1];peak=abs(int(ix)-int(jx))
 def difference(k):
    # Both original knots and delayed knots, with constant extensions.
    i=np.arange(n)
    return np.r_[y-y[np.maximum(i-k,0)],y[np.minimum(i+k,n-1)]-y]
 def first_safe(u,v):
    slope=v-u;sel=slope!=0;level=B/D
    if np.any(abs(u[~sel])>level):return None
    hi=(level-u[sel])/slope[sel];lo=(-level-u[sel])/slope[sel]
    if not len(hi):return 0.
    left=max(0.,float(np.minimum(lo,hi).max()))
    right=min(1.,float(np.maximum(lo,hi).min()))
    return left if left<=right else None
 def edge(direction):
    old=difference(peak)
    for k in range(peak,0 if direction<0 else n-1,direction):
        nxt=difference(k+direction);fraction=first_safe(old,nxt)
        if fraction is not None:return (k+direction*fraction)*dt
        old=nxt
    return None
 return [edge(-1),edge(1)]
def main():
 rows=[]
 for p in sorted(OUT.glob('mesh_h*_k*.npz')):
    with np.load(p) as z:
      h=int(z['h']);t=z['t'];y=z['y'];q=extrema(t,y);k=int(p.stem.split('k')[-1]);pk=D*np.ptp(y)
      b=band(t,y,.227);near=band(t,y,.999*pk)
      r=dict(h=h,clock=k,nx=int(z['nx']),hm=int(z['hm']),ns=int(z['ns']),dt=float(z['dt']),P=q['ceiling'],P_knots=pk,lag=q['lag'],width227=b[1]-b[0],width999=near[1]-near[0],band230=band(t,y,.23),band228=band(t,y,.228))
      rows.append(r)
 rows.sort(key=lambda r:(r['h'],r['clock']))
 a={r['h']:r for r in rows if r['clock']==24};j={'grids':rows,'triples':{}}
 assert set(a)=={12,16,24,32,48,64}
 for key in ['P','lag','width227','width999']:
    ans=[]
    for n in [12,16]:
      coarse,medium,fine=[a[i][key] for i in (n,2*n,4*n)]
      rat=(coarse-medium)/(medium-fine)
      if rat>1:
        p=np.log2(rat);corr=(fine-medium)/(2**p-1);ans.append(dict(h=4*n,p=p,extrapolated=fine+corr,U=1.25*abs(corr)))
      else:ans.append(dict(h=4*n,ratio=rat))
    j['triples'][key]=ans
 h=np.array(sorted(a));p=np.array([a[n]['P'] for n in h])
 fit=least_squares(lambda v:(v[0]+v[1]*(12/h)**v[2]-p)*1e5,[.228,.003,2.],bounds=([0,0,.01],[1,1,8]),xtol=1e-14,ftol=1e-14,gtol=1e-14)
 j['fit']={'P':fit.x[0],'order':fit.x[2],'max_resid':max(abs(fit.fun))/1e5}
 j['half_dt']=next(r['P'] for r in rows if r['clock']==48)-a[24]['P']
 (OUT/'mesh.json').write_text(json.dumps(j,indent=2));print(j['triples'],j['fit'],j['half_dt'])
if __name__=='__main__':main()

