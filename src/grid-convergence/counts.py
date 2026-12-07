"""Decompose stationary exceedance at tau=1000 using one conditional table."""
from pathlib import Path
import csv,json,itertools
import numpy as np
from scipy.stats import qmc,poisson,t
ROOT=Path(__file__).resolve().parents[1];inp=ROOT/'inputs';out=ROOT/'results'
def csvread(name):return list(csv.DictReader((inp/name).open()))
def put(name,rows):
 with (out/name).open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def main():
 mean=1/(1000*(1-np.cos(1.1))); rows=[]; samples=[]
 nc=16; order=16
 shapes=dict(C=np.array([2,-6,5,-4,4]),D=np.convolve([1,-2],[-2,1,-2,2]))
 assert np.max(abs(shapes['D']))==6
 p2=float(csvread('code_single_integral.csv')[0]['conditional'])
 for code,c in shapes.items():
    r3=np.array([float(v['p3']) for v in csvread('three_jump_replicates.csv') if v['code']==code])
    assert len(r3)==16
    for n in range(2,6):
        if n==2:p=p2 if code=='C' else 0.;se=0.
        elif n==3:p=r3.mean();se=r3.std(ddof=1)/np.sqrt(nc)
        else:
            signs=np.array([(1,)+s for s in itertools.product((-1,1),repeat=n-1)])
            dz=np.diff(np.exp(1j*np.c_[np.zeros(len(signs)),1.1*signs.cumsum(1)]),axis=1)
            reps=[]
            for i in range(nc):
                age=np.sort(qmc.Sobol(n,scramble=True,seed=68100+100*n+i).random_base2(order),axis=1)[:,::-1]
                x=5*age;k=x.astype(int);g=c[k]*(1-abs(2*(x-k)-1))/6
                rad=np.abs(g@dz.T);ph=(2/np.pi)*np.arccos(np.minimum(1.,1.87/np.maximum(rad,1e-30)))
                reps.append(ph.mean());samples.append(dict(code=code,n=n,rep=i,prob=reps[-1]))
            p=np.mean(reps);se=np.std(reps,ddof=1)/np.sqrt(nc)
        w=poisson.pmf(n,mean);rows.append(dict(code=code,n=n,Pn=p,se=se,weight=w,contribution=w*p,weighted_se=w*se))
 put('poisson_terms.csv',rows);put('poisson_replicates.csv',samples)
 outrows={}
 for code in shapes:
    a=[r for r in rows if r['code']==code];v=sum(r['contribution'] for r in a)
    outrows[code]=dict(total=v,half95=t.ppf(.975,nc-1)*np.linalg.norm([r['weighted_se'] for r in a]),n4=a[2]['contribution'],P4=a[2]['Pn'],max_tail=poisson.sf(5,mean))
    old=[r for r in csvread('code_strata.csv') if r['code']==code]
    hist=sum(poisson.pmf(int(r['n']),mean)*float(r['conditional']) for r in old)
    archived=next(float(r['prob']) for r in csvread('code_risk.csv') if r['code']==code and r['tau']=='1000')
    assert abs(hist-archived)<1e-23
    outrows[code]['archived_importance_total']=hist
    oldtotal=next(float(r['prob']) for r in csvread('onset.csv') if r['code']==code and r['tau']=='1000')
    oldsum=hist+(p2-float(old[0]['conditional']))*poisson.pmf(2,mean) if code=='C' else hist
    assert abs(oldsum-oldtotal)<1e-23
    outrows[code]['published_source_total']=oldtotal
 (out/'poisson.json').write_text(json.dumps(outrows,indent=2));print(outrows,flush=True)
if __name__=='__main__':main()

