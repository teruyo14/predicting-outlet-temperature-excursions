"""Recompute the direct and modal scores from arrays without importing the experiment code."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

LAGS = np.array([.25,.375,.5,.625,.75,.875,1.,1.25,1.5])
TOL = 1e-12

def digest(data):
    return hashlib.sha256(data).hexdigest()

def arrays(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as data:
        return dict(data)

def maximum(x):
    return (x >= x.max(axis=-1, keepdims=True) - TOL).argmax(axis=-1)

def pulses(steps, period, reuse=False):
    phase = np.arange(len(steps))
    y = np.repeat(steps[:, None, :], len(LAGS), axis=1)
    for j,lag in enumerate(LAGS):
        t = round(lag * 64)
        returning = phase if reuse else (phase + round(16*lag/period)) % len(phase)
        y[:,j,t:] -= steps[returning,:-t]
    return y

def verify_table(actual, reported, keys):
    a=pd.DataFrame(actual).sort_values(keys).reset_index(drop=True)
    b=reported.sort_values(keys).reset_index(drop=True)
    assert len(a)==len(b) and not b.duplicated(keys).any()
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]):
            np.testing.assert_allclose(a[col],b[col],atol=2e-12,rtol=1e-12,equal_nan=True)
        else:
            assert a[col].equals(b[col]),col
    return a

def analyze(z,baseline,out):
    manifest=dict((name,sha) for sha,name in (line.split('  ',1) for line in z.read('MANIFEST.sha256').decode().splitlines()))
    assert set(manifest)==set(z.namelist())-{'MANIFEST.sha256'} and len(set(z.namelist()))==len(z.namelist())
    assert all(digest(z.read(n))==v for n,v in manifest.items())
    files={n[7:] for n in manifest if n.startswith('inputs/')}
    assert all(z.read('inputs/'+n)==baseline.read(n) for n in files)
    lock=json.loads(baseline.read('LOCK.json'));run=digest(baseline.read('LOCK.json'))
    assert files==set(lock['files'])|{'LOCK.json'} and all(digest(baseline.read(n))==h for n,h in lock['files'].items() if n not in {'PROTOCOL.md','ANALYSIS_NOTE.md'})
    cases=lock['cases']; model={c['id']:arrays(z,'inputs/forecasts/'+c['id']+'.npz')['steps'] for c in cases}
    refmap={(c['width'],c['period'],c['rotation'],c['capacity'],c['resistance'],c['steady']):c['id'] for c in cases}
    peak={}; observed={};puls=[];choice=[];window=[];checks=[];mesh=[];inter=[];extras=[];all_names=set()
    for grid in ['gpu32','gpu48']:
        for c in cases:
            if grid=='gpu48' and not c['fine']:continue
            k=c['id'];w,t,r,cap,rc,ss=[c[s] for s in ('width','period','rotation','capacity','resistance','steady')]
            P=1 if ss else 16
            yy=[]
            for i in range(P):
                name=f'raw/{grid}/{k}/phase{i:02d}.npz';d=arrays(z,name);all_names.add(name);y=d['y'];native=d['native']
                assert (str(d['grid']),str(d['case']),int(d['phase']),str(d['run']))==(grid,k,i,run)
                assert y.dtype==np.float64 and y.shape==(10,385) and np.isfinite(y).all() and np.all(y[:,0]==0)
                assert digest(y.tobytes()+native.tobytes())==str(d['sha'])
                if len(native):checks.append([grid,k,'native_phase_'+str(i),np.abs(y[5]-native).max()])
                yy.append(y)
            y=np.stack(yy); ref=y[:,1:]; A=np.abs(ref); p=A.max(2); j=maximum(p); ix=np.arange(P); m=p[ix,j]; times=maximum(A)
            checks.append([grid,k,'step_identity',np.abs(ref-pulses(y[:,0],t)).max()])
            if c['anchor']:
                checks.append([grid,k,'published_settings_replay',np.abs(y[:,:,:193]-arrays(z,'inputs/anchors/'+grid+'.npz')['y']).max()])
            options={'material_phase':pulses(model[k],t)}
            if not c['anchor']:
                options['perfect_contact']=pulses(model[refmap[w,t,r,cap,0,ss]],t)
                options['initial_phase']=pulses(model[k],t,True)
                options['steady']=np.repeat(pulses(model[refmap[w,1,r,cap,rc,True]],1),P,0)
            peak[grid,k]=p,np.abs(options['material_phase']).max(2)
            for i in ix:
                key=dict(grid=grid,case=k,phase=i)
                a3=A[i,:,:193].max(1);jm=maximum(a3);s=np.sort(p[i])
                window.append(dict(**key,best_3=LAGS[jm],best_6=LAGS[j[i]],old_choice_loss=1-p[i,jm]/p[i].max(),peak_gain_3_to_6=p[i].max()/a3.max()-1,best_two_relative_gap=(s[-1]-s[-2])/s[-1],after_3=(times[i]>192).sum(),last_two_samples=(times[i]>=383).sum()))
                if grid=='gpu48':
                    coarse=peak['gpu32',k][0][i];jc=maximum(coarse)
                    mesh.append(dict(**key,main_choice=LAGS[jc],fine_choice=LAGS[j[i]],main_choice_loss_on_fine=1-p[i,jc]/p[i].max(),max_relative_peak_change=np.abs(coarse/p[i]-1).max()))
            for method,pred in options.items():
                Ahat=np.abs(pred);ph=Ahat.max(2);jh=maximum(ph);th=maximum(Ahat)
                for i in ix:
                    key=dict(grid=grid,case=k,phase=i,model=method)
                    choice.append(dict(**key,best=LAGS[j[i]],selected=LAGS[jh[i]],exact=int(jh[i]==j[i]),loss=1-p[i,jh[i]]/p[i].max(),mean_are=np.abs(ph[i]/p[i]-1).mean()))
                    for d,lag in enumerate(LAGS):
                        puls.append(dict(**key,lag=lag,direct=p[i,d],predicted=ph[i,d],signed_error=ph[i,d]/p[i,d]-1,time_ref=times[i,d]/64,time_hat=th[i,d]/64,waveform_error=np.abs(pred[i,d]-ref[i,d]).max()))
                        if method=='material_phase' and not ss and not c['anchor'] and rc>0:
                            ext=ref[i,d]; mod=pred[i,d]
                            extras.append(dict(**key,lag=lag,sign_flip=np.sign(ext[times[i,d]])!=np.sign(mod[th[i,d]]),gap=abs(ext.max()+ext.min()),e=np.abs(ext-mod).max()))
    for grid in ['gpu32','gpu48']:
        for c in cases:
            k=c['id'];w,t,r,cap,rc=[c[s] for s in ('width','period','rotation','capacity','resistance')]
            if (grid,k) not in peak or c['steady'] or c['anchor'] or rc==0:continue
            ks=[k,refmap[w,t,r,cap,0,False],refmap[w,1,r,cap,rc,True],refmap[w,1,r,cap,0,True]]
            for label in ('fixed_0.75','best_tested'):
                effects=[];fracs=[]
                for typ in (0,1):
                    mats=[peak[grid,key][typ] for key in ks]
                    a,b,d,e=[m[:,4] if label=='fixed_0.75' else m.max(axis=1) for m in mats]
                    effects.append(((a-b)-(d-e))/e);fracs.append((a/b,d/e))
                for i,val in enumerate(effects[0]):
                    pk=(k,label,i);delta=res=np.nan
                    if grid=='gpu32':observed[pk]=val
                    else:
                        delta=abs(val-observed[pk]);res=int(val*observed[pk]>0 and abs(val)>.01 and abs(val)>2*delta)
                    f,g=fracs
                    inter.append(dict(grid=grid,case=k,phase=i,observable=label,interaction=val,predicted=effects[1][i],pulsatile_retained_fraction=f[0][i],steady_retained_fraction=f[1][0],fractional_difference=f[0][i]-f[1][0],predicted_fractional_difference=g[0][i]-g[1][0],fine_minus_main_abs=delta,resolved_on_two_grids=res))
    assert all_names=={s for s in manifest if s.startswith('raw/')}
    for name,data,cols in [('pulses',puls,['model','lag']),('choices',choice,['model']),('window',window,[]),('interactions',inter,['observable']),('mesh',mesh,[])]:
        table=pd.read_csv(z.open('scores/'+name+'.csv'));verify_table(data,table,['grid','case','phase']+cols)
        table.to_csv(out/(name+'.csv'),index=False)
    v=pd.read_csv(z.open('scores/verification.csv'));verify_table(pd.DataFrame(checks,columns=['grid','case','kind','error']),v,['grid','case','kind'])
    assert (v.error<=v.tolerance).all()
    v.to_csv(out/'verification.csv',index=False)
    pd.DataFrame(extras).to_csv(out/'lobe.csv',index=False)
    print(f'{len(manifest)} hashes, {len(files)} locked files, {len(all_names)*10} histories, {len(puls)} pulse scores, {len(inter)} interactions, {len(v)} checks; verified.')
    print(v.assign(test=v.kind.str.replace(r'native_phase_\d+','native',regex=True)).groupby('test').error.agg(['size','max']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.results) as z,ZipFile(args.inputs) as baseline:analyze(z,baseline,args.out)
