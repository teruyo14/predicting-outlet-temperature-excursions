"""Frozen validation selection and paired evaluation on held-out rotation and fine grids."""
from experiment import *
from scipy.signal import fftconvolve
METHODS=['adj','PPO','GRPO','adj1','adjopen','adjzero','ES','adjmem']
def selection(methods=METHODS):
    out={}
    for m in methods:
        records=[json.loads(p.read_text()) for p in (OUT/'runs').glob(f'{m}_*.json')]
        rates=sorted(set(r['lr'] for r in records))
        assert len(records)==10
        rate=min(rates,key=lambda l:np.mean([r['selected'][1] for r in records if r['lr']==l]))
        out[m]=[r for r in sorted(records,key=lambda z:z['seed']) if r['lr']==rate]
    return out
def putrows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def physical_peaks(key,dist,u):
    # Exactly reconstruct each of the 32 stored time samples per control period.
    t,g=step_history(key);stride=round(DT/(t[1]-t[0]))
    # Include the final decision-time endpoint and all intermediate samples.
    gt=np.arange(T*stride+1)*DT/stride
    gs=np.column_stack([np.interp(gt,t,g[:,j],right=g[-1,j] if TASK=='momentum' else 0.) for j in range(2)])
    pad=np.vstack([np.zeros((stride,2)),gs,np.repeat(gs[-1:],stride,axis=0)])
    imp=pad[stride:]-pad[:-stride]
    L=(len(imp)//stride)*stride
    ker=imp[:L].reshape(-1,stride,2).transpose(1,0,2)
    # All within-period phases share the same sequence of held inputs.
    action=np.pad(u,((0,0),(0,T-A)))
    from scipy.fft import next_fast_len,rfft,irfft
    n=next_fast_len(T+ker.shape[1]-1)
    df=rfft(dist,n=n)[:,None,:];af=rfft(action,n=n)[:,None,:]
    y=irfft(df*rfft(ker[:,:,0],n=n)[None]+af*rfft(ker[:,:,1],n=n)[None],n=n)[:,:,:T]
    kd,ku=kernel(key)
    last=(dist@kd[::-1]+action@ku[::-1])*SCALE
    return np.maximum(abs(y).max((1,2)),abs(last))
def eval_all():
    out=OUT/'results';out.mkdir(exist_ok=True,parents=True)
    selected=selection();(out/'selection.json').write_text(json.dumps(selected))
    val=batch(np.random.default_rng(67003),192,keys(VAL))
    # Tuned predictive feedback baseline. Same noisy model/measurement mismatch as the actors.
    tunes=[]
    for gain in (-1,-.5,0,.5,1,1.5,2.5):
        for decay in (.4,.75,.98):
            w=np.zeros(F);w[:2]=gain,decay
            tunes.append((roll(w,val,mode=3)[4].sum(1).mean()/A,gain,decay))
    best=min(tunes);wp=np.zeros(F);wp[:2]=best[1:]
    (out/'mpc_validation.json').write_text(json.dumps(dict(best=best,grid=tunes)))
    rows=[];panels={};maxkkt=0.
    order=['off','linearMPC','boxMPC','feedbackMPC','calMPC']+list(selected)
    for pn,plants,rates,count,seed in [('transfer',EXT,(.12,.38),160,97841),('shift',EXT,(.05,.60),96,73021),('mesh',FINE,(.12,.38),160,65214)]:
        if not plants:continue
        store=np.zeros((len(order),5,len(plants),2*count,3))
        rng=np.random.default_rng(seed)
        for ri,rate in enumerate(rates):
            tab,_=setup(True,rate)
            for pi,key in enumerate(plants):
                bat=batch(rng,count,keys([key]),rate=rate)
                for mi,name in enumerate(order):
                    for si in range(5 if name in selected else 1):
                        mode=0;table=TABLE
                        if name in selected:w=np.array(selected[name][si]['selected'][2])
                        elif name=='calMPC':w=BASE;mode=1;table=tab
                        elif name=='feedbackMPC':w=wp;mode=3
                        elif name=='boxMPC':w=BASE;mode=1
                        elif name=='linearMPC':w=BASE
                        else:w=np.zeros(F)
                        _,_,u,y,loss,_,d=roll(w,bat,mode=mode,table=table)
                        maxkkt=max(maxkkt,d[:,1].max())
                        J=loss.sum(1)/A
                        peak=physical_peaks(key,bat[1],u)
                        assert np.all(peak>=np.max(abs(y[:,:-1]),axis=1)*SCALE-1e-9)
                        result=np.stack([J,peak,(u*u).mean(1)],axis=-1)
                        ix=slice(ri*count,(ri+1)*count)
                        if name not in selected:store[mi,:,pi,ix]=result
                        else:store[mi,si,pi,ix]=result
        panels[pn]=store
        for mi,name in enumerate(order):
            for pi,key in enumerate(plants):
                z=store[mi,:,pi]
                rows.append(dict(panel=pn,method=name,rotation_or_tau=key[0],capacity=key[1],grid=('spectral' if TASK=='momentum' else (key[2] or '64x32x16')),
                                 meanJ=z[...,0].mean(),mean_peak=z[...,1].mean(),peak_q95=np.quantile(z[...,1],.95),
                                 mean_u2=z[...,2].mean(),p_over_threshold=(z[...,1]>.8*SCALE).mean()))
    np.savez_compressed(out/'paired.npz',methods=order,**panels)
    putrows(out/'plants.csv',rows)
    comp=[]
    for pn,scores in panels.items():
        # Resample paired seeds and paired load/noise draws within fixed plant and hazard strata.
        rng=np.random.default_rng(901);m,s,p,n,_=scores.shape
        half=n//2;nboot=1800
        seeds=rng.integers(0,s,(nboot,s));inds=np.concatenate([rng.integers(0,half,(nboot,p,half)),half+rng.integers(0,half,(nboot,p,half))],axis=2)
        for j,name in enumerate(order):
            base=scores[order.index('adjmem'),:,:,:,0]
            diff=base-scores[j,:,:,:,0]
            def resample(b):
                a=np.take(diff,seeds[b],axis=0).mean(axis=0)
                return np.take_along_axis(a,inds[b],axis=1).mean()
            ci=np.quantile([resample(b) for b in range(nboot)],[.025,.975])
            z=scores[j];comp.append(dict(panel=pn,method=name,meanJ=z[...,0].mean(),adaptive_minus=diff.mean(),lo95=ci[0],hi95=ci[1],peak=z[...,1].mean(),exceed=(z[...,1]>.8*SCALE).mean(),u2=z[...,2].mean()))
    putrows(out/'comparison.csv',comp)
    print('MPC validation',best,'maximum projected KKT residual',maxkkt,flush=True)
    (out/'qp_check.json').write_text(json.dumps(dict(max_projected_residual=maxkkt)))
    assert maxkkt<1e-5,maxkkt
if __name__=='__main__':eval_all()
