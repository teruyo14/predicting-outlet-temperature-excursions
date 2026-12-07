"""Re-score the returned R72 direct trajectories with the immutable preregistered forecasts."""
from pathlib import Path
import csv,hashlib,io,json,re,sys,zipfile
import numpy as np
from scipy.signal import find_peaks
here=Path(__file__).resolve().parent
archive=here/'Rotating_Duct_R72_GPU_Results.zip'
inputs=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent.parent/'revision72/release/R72_Colab_Inputs.zip'
out=here/'derived';out.mkdir(exist_ok=True)
lags=np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5]);phase=np.arange(16)
def sha(data):return hashlib.sha256(data).hexdigest()
def read_np(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as f:return {k:f[k] for k in f.files}
def curves(steps,T,model):
    waves=np.repeat(steps[:,None,:],9,axis=1)
    for j,l in enumerate(lags):
        k=round(l*64);shift=0 if model=='shift' else round(16*l/T)
        waves[:,j,k:]-=steps[(phase+shift)%16,:-k]
    return waves
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def first(y):return next(int(i) for i in find_peaks(-y)[0] if y[i]<0)
def refine(y,i):
    a,b,c=y[i-1:i+2];return (i+.5*(a-c)/(a-2*b+c))/64
lobe_rows=[];wave_rows=[];rank_rows=[];timing=[];onset=[];ties=[];steps_table=[];mesh=[];identity=[];summary={}
with zipfile.ZipFile(archive) as z,zipfile.ZipFile(inputs) as inp:
    assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
    manifest={n:h for h,n in (v.split('  ',1) for v in z.read('MANIFEST.sha256').decode().splitlines())}
    assert set(manifest)==set(z.namelist())-{'MANIFEST.sha256'} and all(sha(z.read(n))==h for n,h in manifest.items())
    env=json.loads(z.read('report/environment.json'));lock=json.loads(z.read('lock.json'))
    for n in ('lock.json','lock.sha256','discharge_lock.json','discharge_lock.sha256'):assert z.read(n)==inp.read('results/'+n)
    for n,h in lock['files'].items():assert sha(inp.read(n))==h
    for n,h in env['implementation'].items():assert sha(inp.read('code/'+n))==h
    ident=sha(json.dumps([env['implementation'],sha(z.read('lock.json')),sha(z.read('discharge_lock.json')),env['grids']],sort_keys=True).encode())
    assert ident==env['run']
    assert len(lock['rows'])==8
    for row in lock['rows']:
        fname=row['file'];tag=Path(fname).stem;a,T,r=row['flow']
        assert sha(inp.read('results/prediction/'+fname))==row['sha']
        pre=read_np(inp,'results/prediction/'+fname);dis=read_np(inp,'results/discharge/'+fname)
        models={k:curves(pre['steps'] if k!='mean' else np.tile(pre['steps'].mean(0),(16,1)),T,k) for k in ('phase','shift','mean')}
        models['discharge']=curves(dis['steps'],T,'phase')
        for k in ('phase','shift','mean'):np.testing.assert_allclose(models[k],pre[k],atol=3e-15,rtol=0)
        prior=None
        for g in ('coarse','medium','gpu32','gpu48'):
            gpu=g.startswith('gpu');f=read_np(z if gpu else inp,('' if gpu else 'results/')+'reference/'+g+'/'+fname)
            y=f['steps'];assert y.shape==(16,193) and np.isfinite(y).all() and str(f['lock'])==env['forecast_lock']
            tr=curves(y,T,'phase');peaks=abs(tr).max(-1);truej=peaks.argmax(1)
            if gpu:
                assert np.array_equal(f['starts'],phase) and f['returns'].shape==(16,193) and np.isfinite(f['returns']).all()
                selected=np.array(row['choice']['phase'])
                diff=abs(f['returns']-tr[phase,selected]).max(axis=1)
                identity.extend(dict(grid=g,flow=tag,phase=int(i),difference=d) for i,d in enumerate(diff))
                for i in phase:
                    k=first(y[i]);kp=first(pre['steps'][i])
                    steps_table.append(dict(grid=g,flow=tag,A=a,T=T,R=r,phase=int(i),direct=k/64,pred=kp/64,quadratic=refine(y[i],k)))
            if prior is not None:
                for i in phase:
                    j=int(truej[i]);jc=int(prior[i].argmax())
                    mesh.append(dict(grid=g,flow=tag,phase=int(i),previous=lags[jc],fine=lags[j],mean_delta=np.mean(abs(prior[i]-peaks[i])/peaks[i]),max_delta=np.max(abs(prior[i]-peaks[i])/peaks[i]),gap=1-np.sort(peaks[i])[-2]/peaks[i,j]))
            prior=peaks
            if not gpu:continue
            tw=abs(tr).argmax(-1)
            yp0=models['phase'];wp=abs(yp0-tr).max(-1)
            margin=abs(tr.max(-1)+tr.min(-1))
            for i in phase:
                for j,l in enumerate(lags):
                    reversed_sign=bool(np.sign(tr[i,j,tw[i,j]])!=np.sign(yp0[i,j,abs(yp0[i,j]).argmax()]))
                    certified=bool(margin[i,j]>2*wp[i,j])
                    assert not certified or not reversed_sign
                    lobe_rows.append(dict(grid=g,flow=tag,phase=int(i),lag=l,positive=tr[i,j].max(),negative_abs=-tr[i,j].min(),margin_relative=margin[i,j]/peaks[i,j],error_sup=wp[i,j],stable=int(certified),switched=int(reversed_sign)))
            for model,yp in models.items():
                pm=abs(yp).max(-1);jpred=pm.argmax(1);ptime=abs(yp).argmax(-1)
                for i in phase:
                    j,j0=jpred[i],truej[i]
                    rank_rows.append(dict(grid=g,flow=tag,phase=int(i),model=model,chosen=lags[j],optimal=lags[j0],attained=peaks[i,j],best=peaks[i,j0],regret=1-peaks[i,j]/peaks[i,j0]))
                    for l in range(9):
                        signed=(pm[i,l]-peaks[i,l])/peaks[i,l]
                        wave_rows.append(dict(grid=g,flow=tag,phase=int(i),lag=lags[l],model=model,signed=signed,wave=abs(yp[i,l]-tr[i,l]).max()/peaks[i,l]))
                        if model=='phase':timing.append(dict(grid=g,flow=tag,phase=int(i),lag=lags[l],direct=tw[i,l]/64,pred=ptime[i,l]/64,temperature_direct=tr[i,l,tw[i,l]],temperature_pred=yp[i,l,ptime[i,l]],sign_reversal=int(np.sign(tr[i,l,tw[i,l]])!=np.sign(yp[i,l,ptime[i,l]]))))
                    if model=='phase':
                        for delta in (-1,1):
                            jj=jpred[(i+delta)%16];onset.append(dict(grid=g,flow=tag,phase=int(i),delta=delta,correct=int(jj==j0),regret=1-peaks[i,jj]/peaks[i,j0]))
    # Check each reported CPU/GPU overlap, independently using the returned GPU steps.
    overlap=[]
    for n in inp.namelist():
        if not n.startswith('results/ties/') or not n.endswith('.npz'):continue
        v=read_np(inp,n);a,T,r=v['flow'];tag=f'A{a}_P{T}_R{r:+d}';g=str(v['grid']);i=int(v['phase'])
        y=read_np(z,f'reference/{g}/{tag}.npz')['steps'];tr=curves(y,T,'phase')
        for l,ref in zip(v['lags'],v['waves']):
            val=y[i] if l>3 else tr[i,np.flatnonzero(lags==l)[0]]
            overlap.append(dict(grid=g,flow=tag,phase=i,lag=l,difference=abs(val-ref).max()))
    assert len(overlap)==20
    for g in ('gpu32','gpu48'):
        for panel in ('primary','all'):
            sel=lambda rows:[v for v in rows if v['grid']==g and (panel=='all' or v['phase']%4==0)]
            report=json.loads(z.read(f'report/{g}_{panel}/summary.json'));panel_stats={}
            for m in models:
                rr=[x for x in sel(rank_rows) if x['model']==m];ww=[x for x in sel(wave_rows) if x['model']==m];e=np.array([x['signed'] for x in ww]);reg=[x['regret'] for x in rr];w=[x['wave'] for x in ww]
                totals=dict(n=len(rr),correct=sum(x['chosen']==x['optimal'] for x in rr),regretmean=np.mean(reg),regretmax=max(reg),peakmean=np.abs(e).mean(),peakmax=np.abs(e).max(),wavemean=np.mean(w),wavemax=max(w))
                for k,v in totals.items():np.testing.assert_allclose(v,report[m][k],rtol=1e-10,atol=3e-15)
                panel_stats[m]={**totals,'median_abs':np.median(abs(e)),'p95_abs':np.quantile(abs(e),.95),'signed_mean':e.mean(),'overestimates':int((e>0).sum()),'waveforms':len(e)}
            ll=sel(lobe_rows);panel_stats['lobes']=dict(certified=sum(x['stable'] for x in ll),switches=sum(x['switched'] for x in ll),max_switch_margin=max(x['margin_relative'] for x in ll if x['switched']))
            tm=sel(timing);offset=np.array([abs(x['direct']-x['pred']) for x in tm])
            panel_stats['pulse_age']=dict(n=len(tm),within=int(np.sum(offset<=1/64)),mean=offset.mean(),maximum=offset.max(),sign_reversals=sum(x['sign_reversal'] for x in tm))
            panel_stats['offset']={str(k):dict(n=len(v),hits=sum(x['correct'] for x in v),worst=max(x['regret'] for x in v)) for k in (-1,1) for v in [[x for x in sel(onset) if x['delta']==k]]}
            sk=sel(steps_table);ns=len(sk);pairs=[]
            for x in sk:
                if x['R']>0:continue
                y=next(a for a in sk if a['A']==x['A'] and a['T']==x['T'] and a['R']>0 and a['phase']==x['phase'])
                d=y['direct']-x['direct']
                pairs.append(d)
                if d==0 and panel=='all':ties.append(dict(grid=g,A=x['A'],T=x['T'],phase=x['phase'],minus=x['direct'],plus=y['direct'],quadratic_difference=y['quadratic']-x['quadratic'],pred=y['pred']-x['pred']))
            panel_stats['step_age']=dict(within=sum(abs(x['direct']-x['pred'])<=1/64 for x in sk),n=ns,ordered=sum(v>0 for v in pairs),ties=pairs.count(0),pairs=len(pairs))
            mm=sel(mesh);panel_stats['mesh']=dict(changed=sum(x['previous']!=x['fine'] for x in mm),mean=np.mean([x['mean_delta'] for x in mm]),maximum=max(x['max_delta'] for x in mm))
            np.testing.assert_allclose(list(panel_stats['mesh'].values()),[report['mesh'][k] for k in ('changed','mean','maximum')])
            summary[g+'_'+panel]=panel_stats
    assert len(identity)==256 and len(wave_rows)==2*1152*4
    val=json.loads(z.read('report/validation.json'))
    for g in ('gpu32','gpu48'):np.testing.assert_allclose(max(x['difference'] for x in identity if x['grid']==g),val['identity_max_abs'][g],atol=1e-16,rtol=0)
    np.testing.assert_allclose(max(x['difference'] for x in overlap),val['native_overlap_max_abs'],atol=1e-16,rtol=0)
    summary['audit']=dict(zip_sha256=sha(archive.read_bytes()),inputs_sha256=sha(inputs.read_bytes()),files=len(manifest),histories=512,environment=env,validation=val)
phase_bins=[]
for bin16 in range(9):
    subset=[x for x in wave_rows if x['grid']=='gpu48' and round(16*abs(x['lag']/int(x['flow'].split('_')[1][1:])-round(x['lag']/int(x['flow'].split('_')[1][1:]))))==bin16]
    if not subset:continue
    rec=dict(distance_cycles=bin16/16,n=sum(x['model']=='phase' for x in subset))
    for m in models:
        ss=[x for x in subset if x['model']==m]
        rec[m+'_mean_peak_error']=np.mean([abs(x['signed']) for x in ss])
    phase_bins.append(rec)
for k,data in [('phase_separation',phase_bins),('lobes',lobe_rows),('choices',rank_rows),('errors',wave_rows),('pulse_age',timing),('phase_offset',onset),('steps',steps_table),('ties',ties),('mesh',mesh),('direct_return_identity',identity),('native_comparison',overlap)]:save(k,data)
(out/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item()))
for g,r in summary.items():
    if g!='audit':print(g,r['pulse_age'],r['step_age'],r['offset'],'bias',r['phase']['signed_mean'],'over',r['phase']['overestimates'])
print('ties',ties)
