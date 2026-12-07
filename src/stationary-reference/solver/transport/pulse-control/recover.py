"""Prior-to-return observability, reachable gaps and the fixed-action tradeoff."""
from pulse import *
import json
FRESH=[(r,c,'') for r in (-4,-1.5,1.5,4) for c in (.45,.9)]
def candidates():
    g=wave(NOM)
    return np.array([np.stack([np.interp(CLOCK/s,CLOCK,g[:,j],right=0) for j in (0,1)],axis=1) for s in (.65,.8,1.,1.25,1.6)])
def study(stage):
    keys={'initial':TEST,'fine':FINE,'fresh':FRESH}[stage]
    curves=candidates();base=curves[2];trainlib=np.array([wave(k) for k in TRAIN+[NOM]])
    records=[];trade=[];morph=[]
    fixedvals=np.linspace(-.35,0.,71)
    regressors=[]
    for lag in GAPS:
        ix=samples(lag);x=D/np.sqrt(2)*curves[:,ix]*[1,-1]
        lam=.015**2
        inv=np.linalg.inv(np.einsum('mki,mkj->mij',x,x)+lam*np.eye(2))
        factors=np.einsum('mij,mkj->mik',inv,x)
        bias=lam*inv.sum(2)
        v=[]
        for g in curves:
            b,h,_=response(g,lag,64,1);up=g.copy();up[:,1]=0;bu=response(up,lag,64,1)[0]
            v.append((bu,b-bu,h))
        # Coefficients multiply B_up, B_down and H_down independently; all are signed.
        regressors.append((ix,x,lam,factors,bias,np.array(v)))
    for k,key in enumerate(keys):
        g=wave(key)
        rng=np.random.default_rng(8317+k+(0 if stage=='initial' else len(TEST) if stage=='fine' else 8100))
        for lag,(ix,x,lam,factors,bias,V) in zip(GAPS,regressors):
            B,H,pre=response(g,lag,64,1)
            Bup,Hup,_=response(g,lag,64,0)
            baseline=max(pre,max(abs(B)));iscross=baseline>.23+1e-10
            if stage=='fresh':
                for p in (0,1):
                    z=envelope(g,lag,64,p,.35)
                    morph.append(dict(R=key[0],c=key[1],gap=lag*DT,port=p,**z))
            obs=D*(g[ix,0]-g[ix,1])/np.sqrt(2)+rng.normal(0,.0027,(32,len(ix)))
            ab=(np.einsum('mik,nk->nmi',factors,obs)+bias).clip(.35,2.2)
            residual=np.einsum('mki,nmi->nmk',x,ab)-obs[:,None,:]
            score=(residual**2).sum(2)+lam*((ab-1)**2).sum(2)
            valid=score<=score.min(1,keepdims=True)+3*.0027**2+.005**2*len(ix)
            basec=np.einsum('nmi,mij->nmj',ab,V[:,:2,:]);hh=ab[:,:,1,None]*V[None,:,2,:]
            two=np.array([choose(b[2],h[2]) for b,h in zip(basec,hh)])
            robust=np.array([choose(b[v].ravel(),h[v].ravel()) for b,h,v in zip(basec,hh,valid)])
            sel=np.argmin(score,axis=1);single=np.array([choose(b[i],h[i]) for b,h,i in zip(basec,hh,sel)])
            _,weights=fit(obs,lag,trainlib,'templates');parts=[response(t,lag,64,1)[:2] for t in trainlib]
            templ=np.array([choose(b,h) for b,h in zip(weights@np.array([j[0] for j in parts]),weights@np.array([j[1] for j in parts]))])
            fixed=np.full(32,-.07)
            allm={'two_gain':two,'stretch_one':single,'stretch_set':robust,'templates':templ,
                  'constant':fixed,'off':np.zeros(32),'nominal':np.full(32,choose(*response(base,lag,64,1)[:2])),
                  'oracle':np.full(32,choose(B,H)), 'saturated':np.full(32,-.35)}
            for m,a in allm.items():
                peaks=probs(a,B,H,pre)
                records.append(dict(R=key[0],c=key[1],gap=lag*DT,method=m,baseline=baseline,open_cross=int(iscross),n=32,
                                    cross=int(sum(peaks>.23+1e-10)),peak=peaks.mean(),mean_a=a.mean(),abs_a=abs(a).mean(),
                                    nmodels=valid.sum(1).mean() if m=='stretch_set' else 1))
            pk=probs(fixedvals,B,H,pre)
            for a,peak in zip(fixedvals,pk):
                trade.append(dict(R=key[0],c=key[1],gap=lag*DT,amplitude=a,open_cross=int(iscross),cross=int(peak>.23+1e-10),peak=peak))
    write(f'{stage}_intervention.csv',records);write(f'{stage}_fixed.csv',trade)
    if morph:write('fresh_geometry.csv',morph)
if __name__=='__main__':study(sys.argv[1])
