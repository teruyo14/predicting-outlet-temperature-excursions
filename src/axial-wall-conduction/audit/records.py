"""Independent audits of terminal continuation and of off-clock pulse constraints."""
from pathlib import Path
from zipfile import ZipFile
import io,csv,json
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'inputs';OUT=ROOT/'results'
D=2*np.sin(.55)
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def terminal():
    rows=[]
    with ZipFile(IN/'PRFluids_Transport_GPU_Results.zip') as z:
        widths=list(csv.DictReader(io.StringIO(z.read('widths.csv').decode())))
        cases={ (int(r['R']),float(r['c']),int(r['k']),float(r['split']),float(r['margin'])):r for r in widths if int(r['nx'])==192 and int(r['sub'])==2}
        for name in z.namelist():
            if not name.startswith('results/x192') or not name.endswith('_s2.npz'):continue
            with np.load(io.BytesIO(z.read(name))) as f:
                g=f['g'];r,c,k,split=[float(f[s]) for s in ('R','c','k','split')]
            e=g[-1];P=D*np.ptp(g);S=D*max(abs(g));Sc=max(S,D*max(abs(e-g)));eta=1-S/P
            for eps in (.001,.002,.005,.01,.02,.04,.08):
                recorded=cases[r,c,k,split,eps]['bounded']=='True'
                sep=abs(eps-eta);bound=D*abs(e)/P;d0=S/P-(1-eps);dc=Sc/P-(1-eps)
                assert abs((Sc-S)/P)<=bound+1e-15 and sep>bound and ((dc>0)==(d0>0)==(not recorded))
                rows.append(dict(R=r,c=c,K=k,split=split,epsilon=eps,P=P,e=e,S1=S,Sconstant=Sc,eta=eta,
                        separation=sep,bound=bound,slack=sep-bound,zero_margin=d0,constant_margin=dc,bounded=recorded))
    assert len(rows)==1260
    save('terminal_1260.csv',rows)
    return dict(n=len(rows),open=sum(not r['bounded'] for r in rows),finite=sum(r['bounded'] for r in rows),min_slack=min(r['slack'] for r in rows),min_sep=min(r['separation'] for r in rows),max_bound=max(r['bound'] for r in rows),max_change=max((r['Sconstant']-r['S1'])/r['P'] for r in rows))
def certificate():
    rows=[]
    for fn in sorted(IN.glob('ports*.npz')):
        with np.load(fn) as f:g=f['g'];dt=float(f['clock'])
        t=np.arange(len(g)+1)*dt;g=np.vstack([g,[0.,0.]])
        G=D*(g[:,0]-g[:,1])/np.sqrt(2)
        for lag,tc,width in [(.3531,.3178,.3991),(.6789,.7122,.4073),(1.3021,1.2897,.3938)]:
            times=np.unique(np.r_[t,t+lag,t+tc,t+tc+width])
            baseline=np.interp(times,t,G)-np.interp(times-lag,t,G)
            for p in [0,1]:
                pulse=np.interp(times-tc,t,g[:,p])-np.interp(times-tc-width,t,g[:,p])
                A=np.vstack([np.c_[pulse,-np.ones(len(pulse))],np.c_[-pulse,-np.ones(len(pulse))]])
                lp=linprog([0,1],A_ub=A,b_ub=np.r_[-baseline,baseline],bounds=[(-.35,.35),(0,None)],method='highs')
                assert lp.success
                lo=0.;hi=float(max(abs(baseline)))
                nz=abs(pulse)>1e-15
                for _ in range(60):
                    y=(lo+hi)/2;left=(-y-baseline[nz])/pulse[nz];right=(y-baseline[nz])/pulse[nz]
                    if (max(abs(baseline[~nz]),default=0)<=y and max(-.35,np.minimum(left,right).max())<=min(.35,np.maximum(left,right).min())):hi=y
                    else:lo=y
                rows.append(dict(input=fn.name,port=p,lag=lag,start=tc,width=width,knots=len(times),interval=hi,LP=lp.fun,error=abs(hi-lp.fun)))
    assert len(rows)==12 and max(r['error'] for r in rows)<1e-7
    save('offclock_12.csv',rows)
    return dict(n=len(rows),max_error=max(r['error'] for r in rows))
if __name__=='__main__':
    r=dict(terminal=terminal(),offclock=certificate());(OUT/'audits.json').write_text(json.dumps(r,indent=2));print(r)

