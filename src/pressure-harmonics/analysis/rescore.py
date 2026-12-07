"""Independent re-score of the fixed predictions and 12,800 physical GPU histories.
Usage: python rescore.py (in any working directory; adjacent ZIP files required).
"""
import hashlib,io,json,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
D=Path(__file__).resolve().parent;out=D/'derived';out.mkdir(exist_ok=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
def arrays(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as f:return {k:f[k] for k in f.files}
def need(x,label):
    if not x:raise ValueError(label)
def csv(z,name):return pd.read_csv(z.open('scores/'+name+'.csv'),keep_default_na=False)
def check(a,b,key):
    a=a.sort_values(key).reset_index(drop=True);b=b.sort_values(key).reset_index(drop=True)
    assert len(a)==len(b) and not a.duplicated(key).any() and not b.duplicated(key).any()
    for k in b.columns:
        if b[k].dtype.kind in 'iuf':np.testing.assert_allclose(a[k],b[k],rtol=3e-12,atol=5e-15,err_msg=k)
        else:assert np.array_equal(a[k].values,b[k].values),k
def pred_steps(y,T,mode):
    if mode=='mean':y=np.tile(y.mean(0),(16,1))
    val=np.zeros((16,9,193))
    for i in range(16):
        for j,l in enumerate(lags):
            k=round(l*64);end=(i+round(l/T*16))%16 if mode=='phase' else i
            val[i,j]=y[i];val[i,j,k:]-=y[end,:193-k]
    return val
def first(y):
    i=find_peaks(-y)[0];i=i[y[i]<0];return int(i[0]) if len(i) else -1
def frame(items):return pd.DataFrame(items)
lags=np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5])
rank=[];errors=[];ages=[];firsts=[];onsets=[];validation=[];mesh=[];rotation=[];models={};peaks={};identity={};checked=0
a=D/'Rotating_Duct_R74_GPU_Results.zip';b=D/'R74_Colab_Inputs.zip';cfile=D/'R74_CPU_reference.zip'
with zipfile.ZipFile(a) as z,zipfile.ZipFile(b) as inp,zipfile.ZipFile(cfile) as cpu:
    for archive in (z,inp,cpu):need(archive.testzip() is None and len(set(archive.namelist()))==len(archive.namelist()),'ZIP integrity')
    need(sha(inp.read('LOCK.json'))=='25e292f929b74c480d3fbae5d4d95fece28d1d9b7b9111de505c373d83332077','production forecast lock')
    checks=dict((n,h) for h,n in (s.split('  ',1) for s in z.read('MANIFEST.sha256').decode().splitlines()))
    need(len(checks)==1292 and set(checks)==set(z.namelist())-{'MANIFEST.sha256'} and all(sha(z.read(n))==h for n,h in checks.items()),'manifest')
    locked=json.loads(inp.read('LOCK.json'));env=json.loads(z.read('scores/environment.json'))
    need(z.read('LOCK.json')==inp.read('LOCK.json') and z.read('PROTOCOL.md')==inp.read('PROTOCOL.md'),'mismatched protocol')
    need(all(sha(inp.read(n))==h for n,h in locked['sha256'].items() if n != 'PROTOCOL.md'),'changed numerical input')
    token=sha(inp.read('LOCK.json'));run=sha((token+''.join(sha(inp.read(n)) for n in sorted(k for k in inp.namelist() if k.startswith('code/') and k.endswith('.py')))).encode())
    assert token==env['forecast_sha256'] and run==env['run'] and env['histories']==12800
    cases=locked['cases'];fine={c['id'] for c in cases if c['fine']};anchors=[c['id'] for c in cases if c['fine']][::15]
    for grid in ('cpu12','gpu32','gpu48'):
        for c in cases:
            tag=c['id'];T=c['period']
            if grid=='gpu48' and tag not in fine:continue
            cm=dict(grid=grid,case=tag,waveform='two_harmonics' if c['harmonic'] else 'sine')
            if grid=='cpu12':
                v=arrays(cpu,'cpu12/'+tag+'.npz');y=v['y'];assert str(v['lock'])==token and sha(y.tobytes())==str(v['sha'])
            else:
                rows=[]
                for i in range(16):
                    v=arrays(z,f'raw/{grid}/{tag}/phase{i:02d}.npz');yy=v['y'];n=v['native']
                    need(str(v['run'])==run and str(v['case'])==tag and str(v['grid'])==grid and int(v['phase'])==i,'checkpoint identity')
                    need(n.shape==((193,) if tag in anchors and i==3 else (0,)) and np.isfinite(n).all() and sha(yy.tobytes()+n.tobytes())==str(v['sha']),'checkpoint hash')
                    if n.size:validation.append(dict(kind='native',grid=grid,case=tag,error=abs(yy[5]-n).max(),tolerance=3e-8))
                    rows.append(yy)
                y=np.stack(rows);checked+=160
            assert y.shape==(16,10,193) and y.dtype==np.float64 and np.isfinite(y).all() and np.all(y[:,:,0]==0)
            step=y[:,0];pulse=y[:,1:];P=abs(pulse).max(2);need(P.min()>0,'null peak');peaks[grid,tag]=P
            identity[grid,tag]=float(abs(pulse-pred_steps(step,T,'phase')).max())
            validation.append(dict(kind='superposition',grid=grid,case=tag,error=identity[grid,tag],tolerance=3e-9))
            f=arrays(inp,'forecasts/'+tag+'.npz')
            arg=P.argmax(1);case_age=abs(pulse).argmax(2)
            for i in range(16):firsts.append(dict(**cm,phase=i,direct=first(step[i]),pred=first(f['phase'][i])))
            for name in ('phase','discharge','shift','mean'):
                pred=pred_steps(f['discharge' if name=='discharge' else 'phase'],T,'phase' if name=='discharge' else name)
                phat=abs(pred).max(2);chosen=phat.argmax(1)
                models[tag,name]=chosen
                for i,ii in enumerate(chosen):
                    j=arg[i];ref=P[i,j];sel=P[i,ii];sort=np.argsort(-P[i],kind='stable')
                    rank.append(dict(**cm,phase=i,model=name,correct=int(j==ii),lag=lags[ii],best=lags[j],regret=(ref-sel)/ref,
                                     attained=sel,optimum=ref,pred_choice_rank=1+int(np.where(sort==ii)[0][0]),gap=(ref-P[i,sort[1]])/ref))
                    if name=='phase':
                        for delta in (-1,1):
                            jj=chosen[(i+delta)%16]
                            onsets.append(dict(**cm,phase=i,delta=delta,correct=int(j==jj),regret=(ref-P[i,jj])/ref))
                    for j,l in enumerate(lags):
                        yy=pulse[i,j];hh=pred[i,j];Pij=P[i,j];maxerr=abs(hh-yy).max()
                        errors.append(dict(**cm,phase=i,model=name,lag=l,signed=(phat[i,j]-Pij)/Pij,sup=maxerr/Pij))
                        if name=='phase':
                            t=int(case_age[i,j]);u=int(abs(hh).argmax());gap=abs(yy.max()+yy.min())
                            ages.append(dict(**cm,phase=i,lag=l,direct_sample=t,pred_sample=u,error_t0=abs(t-u)/64,
                                     sign_flip=int(np.sign(hh[u])!=np.sign(yy[t])),margin=gap/Pij,certified=int(gap>2*maxerr),direct_value=yy[t],pred_value=hh[u]))
    need(checked==12800,'coverage')
    for low,high in [('cpu12','gpu32'),('gpu32','gpu48')]:
        for c in cases:
            tag=c['id']
            if (high,tag) not in peaks:continue
            A=peaks[low,tag];B=peaks[high,tag]
            for i,(aa,bb) in enumerate(zip(A,B)):
                j=aa.argmax();k=bb.argmax();d=abs(aa-bb)/bb
                mesh.append(dict(low=low,high=high,case=tag,phase=i,winner_changed=int(j!=k),mean_relative=d.mean(),max_relative=d.max(),low_lag=lags[j],high_lag=lags[k],loss_on_high=1-bb[j]/bb[k],
                       fine_gap=1-np.sort(bb)[-2]/bb[k],chosen_lag=lags[models[tag,'phase'][i]],low_top=aa[j],low_alt=aa[k],high_top=bb[k],high_alt=bb[j]))
    rank=frame(rank);errors=frame(errors);ages=frame(ages);firsts=frame(firsts);onsets=frame(onsets);mesh=frame(mesh);validation=frame(validation)
    for grid in ('cpu12','gpu32','gpu48'):
        sub=firsts[firsts.grid==grid].set_index(['case','phase'])
        for c in cases:
            tag=c['id']
            if c['rotation']<0 or (grid=='gpu48' and tag not in fine):continue
            for i in range(16):
                neg=tag.replace('R+4','R-4');minus=sub.loc[neg,i];plus=sub.loc[tag,i]
                assert min(minus.direct,plus.direct,minus.pred,plus.pred)>=0
                rotation.append(dict(grid=grid,positive_case=tag,negative_case=neg,phase=i,direct_delta_samples=plus.direct-minus.direct,pred_delta_samples=plus.pred-minus.pred))
    rotation=frame(rotation)
    for df,n,key in [(rank,'rank',['grid','case','phase','model']),(errors,'error',['grid','case','phase','model','lag']),(ages,'peak_age',['grid','case','phase','lag']),(firsts,'first_minimum',['grid','case','phase']),(rotation,'rotation_pairs',['grid','positive_case','phase']),(onsets,'onset',['grid','case','phase','delta']),(validation,'validation',['kind','case','grid'])]:
        check(df[df.grid!='cpu12'],csv(z,n),key)
    check(mesh[mesh.high=='gpu48'],csv(z,'mesh'),['case','phase'])
    need((validation.error<=validation.tolerance).all(),'gate')
    # Reproduce the entire supplied summary, including four fixed phases and each flow.
    stats=[]
    for selection in ['all','quarter']:
        rk=rank if selection=='all' else rank[rank.phase%4==0];ee=errors if selection=='all' else errors[errors.phase%4==0]
        for extra in ([],['waveform'],['case']):
            keys=['grid','model']+extra;groups=ee.groupby(keys)
            for k,r0 in rk.groupby(keys):
                e0=groups.get_group(k);e=e0.signed.abs()
                rec=dict(case='',waveform='',selection=selection);rec.update(zip(keys,k))
                stats.append(dict(**rec,starts=len(r0),hits=r0.correct.sum(),regret_mean=r0.regret.mean(),regret_max=r0.regret.max(),within_one_percent=(r0.regret<=.01).sum(),
                    pulses=len(e0),peak_mean=e.mean(),peak_p95=e.quantile(.95),peak_max=e.max(),bias=e0.signed.mean(),wave_sup_mean=e0.sup.mean()))
    stats=frame(stats)
    check(stats[stats.grid!='cpu12'],csv(z,'summary'),['grid','selection','model','case','waveform'])
    # Verify the exceptional GPU pair against the earlier, independent native integrations at the same grid.
    native_check=[]
    for g,rate in [('gpu32',128),('gpu48',256)]:
        for s in ['-4','+4']:
            tag='A4_P2_Re9_E45_H0_R'+s;manual=arrays(cpu,f'reversal/{g}_{s}.npz')['y'];dense=arrays(cpu,f'dense/{g}_{s}.npz')['y']
            need(np.array_equal(dense[::rate//64],manual),'dense reference')
            d=None
            if g=='gpu32':d=float(np.max(abs(arrays(z,f'raw/{g}/{tag}/phase01.npz')['y'][0]-manual)))
            native_check.append(dict(grid=g,rotation=s,dense_first=first(dense)/rate,sampled_first=first(manual)/64,gpu_cpu_diff=d))
    audit=dict(input_sha=sha(b.read_bytes()),output_sha=sha(a.read_bytes()),members=len(checks),histories=checked,samples=193,
      anchors=anchors,environment=env,counterexample=native_check)
    (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
for n,v in dict(summary=stats,rank=rank,mesh=mesh,peak_age=ages,first_minimum=firsts,rotation_pairs=rotation,onset=onsets,validation=validation,error=errors).items():v.to_csv(out/(n+'.csv'),index=False)
print('Verified every archived score table, 64 fixed forecasts and all 12,800 histories.')
