"""Fixed-history diagnostic of ignoring box constraints in the first-move feature."""
from feedback import *
from scipy.optimize import lsq_linear
def cases(item):
    scheme,r,rate=item;lag,n,cut=DESIGNS['D12'];h=delay_audit.delayed(bank(),lag);k=np.arange(n)
    obj=[matrices(v[1],n) for v in h];aug=[np.vstack((M,.2*np.eye(10))) for M in obj]
    operators=[-np.linalg.solve(M.T@M+.04*np.eye(10),M.T) for M in obj]
    seed=718310+round(100*rate);d,eps=delay_audit.contexts(seed,32,rate)
    ctx=(np.zeros(len(d),dtype=np.int32),d,eps)
    with np.load(INP/'plant_impulses.npz') as p:plant=delay_audit.delayed(p[scheme+str(r)][None],2)
    y,u,_=replay(library(),ctx,plant,rows(h,n),cut,[1.,1.],True);log=np.zeros((len(d),7));data=[];max_kkt=0.
    for t in range(19):
        prior_d=d[:,:t][:,::-1];prior_u=u[:,:t][:,::-1]
        error=(y[:,t-1] if t else np.zeros(len(d)))[:,None]+eps[:,t,None]-prior_d@h[:,0,:t].T-prior_u@h[:,1,:t].T
        if t:log-=.5*(error/.10)**2
        if t not in (0,6,12,18):continue
        w=np.exp(log-log.max(1)[:,None]);w/=w.sum(1)[:,None]
        x=np.stack([prior_d@h[:,0,j+1:j+1+t].T+prior_u@h[:,1,j+1:j+1+t].T
            +d[:,t,None]*(h[:,0,:j+1]@(.75**np.arange(j,-1,-1)))+error*.75**j for j in k],axis=-1)
        for i in range(len(d)):
            free=bounded=future_mass=0.
            for m in range(7):
                v=operators[m]@x[i,m];free+=w[i,m]*v[0];future_mass+=w[i,m]*np.any(abs(v[1:])>1+1e-10)
                if max(abs(v))>1:
                    b=np.r_[-x[i,m],np.zeros(10)];ans=lsq_linear(aug[m],b,bounds=(-1,1),method='bvls',tol=1e-12);assert ans.success
                    z=ans.x;grad=aug[m].T@(aug[m]@z-b)
                    max_kkt=max(max_kkt,max(abs(z-np.clip(z-grad,-1,1))))
                else:z=v
                bounded+=w[i,m]*z[0]
            applied=np.clip(free,-1,1);assert abs(applied-u[i,t])<2e-12
            data.append((scheme,r,rate,i,t,future_mass,applied,bounded,abs(applied-bounded)))
    return data,max_kkt
def main():
    tasks=[(s,r,p) for s in ('DC','RC') for r in R for p in RATES]
    with ProcessPoolExecutor(4) as pool:allrows=list(pool.map(cases,tasks))
    flat=[v for a,_ in allrows for v in a];bound=max(k for _,k in allrows);assert bound<1e-9
    with (OUT/'saturation.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['scheme','R','rate','history','decision','posterior_future_overflow','linear_clipped','per_model_bounded','abs_delta']);w.writerows(flat)
    summary={}
    for s in ('DC','RC'):
        v=np.array([a[5:] for a in flat if a[0]==s])
        summary[s]=dict(states=len(v),future_mass=v[:,0].mean(),mean_delta=v[:,-1].mean(),max_delta=v[:,-1].max(),fraction_over_point01=(v[:,-1]>.01).mean())
    summary['projected_gradient_linf']=bound
    (OUT/'saturation.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
