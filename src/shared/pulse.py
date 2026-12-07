"""Two-port return experiments on fixed, independently simulated thermal ducts."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
DT=.00625; D=2*np.sin(.55); CLOCK=np.arange(1601)*DT; GAPS=np.arange(8,321,2)
TRAIN=[(r,c,'') for r in (-2.5,0,2.5) for c in (.3,1.2)]
DEV=[(r,.6,'') for r in (-2.5,0,2.5)]
TEST=[(r,c,'') for r in (-4,4) for c in (.3,.6,1.2)]
FINE=[(r,.6,'_96x64x32') for r in (0,4)]
NOM=(0,.6,'')
def wave(key):
    r,c,s=key;name=f'ports_R{r:g}_c{c:g}{s}.npz'
    path=HERE/'inputs'/name
    if not path.is_file():path=HERE/'newflows'/name
    if not path.is_file():path=HERE.parent/'results/delay'/name
    with np.load(path) as f:
        assert np.isclose(float(f['clock']),DT)
        return f['g'].copy()
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def response(g,lag,width,port):
    # Post-return age s; B(s)=D[G(s+lag)-G(s)] and H(s)=g_p(s)-g_p(s-width).
    G=(g[:,0]-g[:,1])/np.sqrt(2);pad=np.r_[G,np.zeros(lag)]
    B=D*(pad[lag:]-G);post=np.pad(g[:,port],(0,width))
    H=post[:len(G)]-np.pad(g[:,port],(width,0))[:len(G)]
    extra=g[-width:,port]
    # Include the complete support of the correction, including its terminal negative tail.
    return np.r_[B,np.zeros(width)],np.r_[H,-extra],D*max(abs(G[:lag+1]))
def interval(B,H,target,cap):
    pos=H>1e-13;neg=H< -1e-13
    low=max(-cap,np.max((-target-B[pos])/H[pos],initial=-np.inf),np.max((target-B[neg])/H[neg],initial=-np.inf))
    high=min(cap,np.min((target-B[pos])/H[pos],initial=np.inf),np.min((-target-B[neg])/H[neg],initial=np.inf))
    return low,high,max(abs(B[~(pos|neg)]),default=0.)<=target+1e-12
def choose(B,H,target=.22,cap=.35):
    lo,hi,ok=interval(B,H,target,cap)
    if ok and lo<=hi:return float(np.clip(0,lo,hi))
    # Convex piecewise linear minimax in one scalar. The subgradient is the signed active impulse.
    a,b=-cap,cap
    for _ in range(30):
        m=(a+b)*.5;y=B+m*H;i=np.argmax(abs(y))
        if y[i]*H[i]>0:b=m
        else:a=m
    return (a+b)*.5
def envelope(g,lag,width,port,cap):
    B,H,pre=response(g,lag,width,port)
    act=choose(B,H,0,cap);M0=max(abs(B));j=np.argmax(abs(B))
    return dict(off=max(pre,M0),best=max(pre,max(abs(B+act*H))),post0=M0,postbest=max(abs(B+act*H)),local_lb=max(pre,M0-cap*abs(H[j])),pre=pre,a=act)
def samples(lag):
    return np.unique(np.r_[np.arange(0,lag+1,8),lag])
def fit(obs,lag,library,kind):
    ix=samples(lag);nom=library[-1]
    if kind=='nominal':return np.ones((len(obs),2)),None
    if kind=='gain':
        X=D/np.sqrt(2)*nom[ix]*[1,-1]
        prior=.015**2*np.eye(2)
        ab=np.linalg.solve(X.T@X+prior,(obs@X).T+prior@np.ones((2,len(obs)))).T
        return ab.clip(.35,2.2),None
    preds=D*(library[:,ix,0]-library[:,ix,1])/np.sqrt(2)
    # Noise and model discrepancy are distinct. Fixed 0.012 temperature width for template choice.
    z=-.5*np.sum((obs[:,None,:]-preds[None])**2,axis=2)/.012**2
    z-=z.max(axis=1)[:,None];weight=np.exp(z);weight/=weight.sum(axis=1)[:,None]
    return None,weight
def probs(acts,B,H,pre):
    peak=np.maximum(pre,abs(B[None]+acts[:,None]*H).max(1))
    return peak
def geometry():
    rows=[]
    for key in TRAIN+DEV+TEST+FINE:
        g=wave(key)
        for port in (0,1):
            for width in (32,64,128):
                for cap in (.15,.35,.60):
                    for lag in GAPS:
                        vals=envelope(g,lag,width,port,cap)
                        rows.append(dict(R=key[0],c=key[1],grid=key[2] or '64x32x16',port=port,width=width*DT,cap=cap,gap=lag*DT,**vals))
    write('geometry.csv',rows)
def trials():
    library=np.array([wave(k) for k in TRAIN+[NOM]])
    rows=[];details=[]
    # One fixed correction chosen on the independent validation flows using the 0.22 working target.
    candidates=np.linspace(-.35,.35,71);cost=np.zeros(len(candidates))
    for key in DEV:
        g=wave(key)
        for lag in GAPS:
            B,H,pre=response(g,lag,64,1);maxi=probs(candidates,B,H,pre)
            cost+=np.maximum(maxi-.22,0.)**2+.0005*candidates**2
    fixed=candidates[np.argmin(cost)]
    for k,key in enumerate(TEST+FINE):
        g=wave(key);rng=np.random.default_rng(8317+k)
        for lag in GAPS:
            B,H,pre=response(g,lag,64,1);ix=samples(lag)
            obs=D*(g[ix,0]-g[ix,1])/np.sqrt(2)+rng.normal(0,.0027,(32,len(ix)))
            pair=[response(x,lag,64,1)[:2] for x in library]
            nom=library[-1];bn,hn=pair[-1]
            aa,ww=fit(obs,lag,library,'gain');_,weights=fit(obs,lag,library,'templates')
            gup=nom.copy();gup[:,1]=0;bu=response(gup,lag,64,1)[0];bd=bn-bu
            baseline=max(pre,max(abs(B)))
            methods={'off':np.zeros(32),'constant':np.full(32,fixed),
                     'nominal':np.full(32,choose(bn,hn)),
                     'two_gain':np.array([choose(u*bu+v*bd,v*hn) for u,v in aa]),
                     'templates':np.array([choose(b,h) for b,h in zip(weights@np.array([j[0] for j in pair]),weights@np.array([j[1] for j in pair]))]),
                     'oracle':np.full(32,choose(B,H))}
            for m,acts in methods.items():
                peaks=probs(acts,B,H,pre)
                rows.append(dict(R=key[0],c=key[1],grid=key[2] or '64x32x16',gap=lag*DT,method=m,baseline=baseline,
                                 open_cross=int(baseline>.23+1e-10),n=len(acts),cross=int(np.sum(peaks>.23+1e-10)),
                                 peak=peaks.mean(),abs_a=abs(acts).mean(),mean_a=acts.mean()))
                if lag in (48,108,176) and key==(4,.6,''):
                    details.append(dict(gap=lag*DT,method=m,a=acts[0],peak=peaks[0]))
    write('interventions.csv',rows);write('examples.csv',details)
def check():
    for key in [NOM,TEST[-2]]:
        for lag in (8,70,108,320):
            B,H,pre=response(wave(key),lag,64,1)
            sol=linprog([0,1],A_ub=np.vstack((np.column_stack((H,-np.ones(len(H)))),np.column_stack((-H,-np.ones(len(H)))))),b_ub=np.r_[-B,B],bounds=[(-.35,.35),(0,None)],method='highs')
            assert sol.success and abs(max(abs(B+choose(B,H,0)*H))-sol.fun)<1e-8
            a=choose(B,H);assert abs(choose(-B,H)+a)<1e-7
            assert max(abs(B+a*H))<=max(.22,sol.fun)+1e-8
    print('One-dimensional minimax agrees with linear programming; sign reversal and all-time envelope checked.')
if __name__=='__main__':{'geometry':geometry,'trials':trials,'check':check}[sys.argv[1]]()
