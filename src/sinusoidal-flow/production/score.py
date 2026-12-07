"""Compare each forecast with the finer numerical solution on a discrete menu and time window."""
import csv
from reference import *
from discharge import verify
def write_csv(name,records):
    with name.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
def score(grid='medium',base='coarse',allphase=False,folder=None):
    folder=Path(folder or OUT/'scores'/grid);folder.mkdir(parents=True,exist_ok=True)
    doc,d=lock();verify();rows=[];choices=[];physical=[];mesh=[];flows=[]
    subset=list(range(16)) if allphase else [0,4,8,12]
    for row in doc['rows']:
        flow=tuple(row['flow']);a,p,r=flow;tag=key(flow)
        with np.load(OUT/'prediction'/row['file']) as z:models={m:z[m] for m in ('phase','shift','mean')}
        with np.load(OUT/'discharge'/row['file']) as z:models['discharge']=z['pulses']
        with np.load(OUT/'reference'/grid/row['file']) as v:
            assert str(v['lock'])==d
            truth=pulses(v['steps'],p,'phase')
            for i,ret in zip(v['starts'],v['returns']):
                j=row['choice']['phase'][i]
                physical.append(dict(flow=tag,phase=int(i),lag=LAGS[j],identity_sup=float(abs(ret-truth[i,j]).max())))
        with np.load(OUT/'reference'/base/row['file']) as v:
            assert str(v['lock'])==d
            coarse=abs(pulses(v['steps'],p,'phase')).max(-1)
        peaks=abs(truth).max(-1)
        for i in subset:
            j0=peaks[i].argmax();jc=coarse[i].argmax()
            mesh.append(dict(flow=tag,phase=i,coarse=LAGS[jc],fine=LAGS[j0],changed=int(j0!=jc),max_peak_rel=float(max(abs(coarse[i]-peaks[i])/peaks[i])),mean_peak_rel=float(np.mean(abs(coarse[i]-peaks[i])/peaks[i])),runner_up_gap=1-np.sort(peaks[i])[-2]/peaks[i,j0]))
            for m,pred in models.items():
                pp=abs(pred[i]).max(-1);j=pp.argmax()
                choices.append(dict(flow=tag,phase=i,model=m,pred=LAGS[j],direct=LAGS[j0],match=int(j==j0),regret=1-peaks[i,j]/peaks[i,j0]))
                for l,lag in enumerate(LAGS):
                    rows.append(dict(flow=tag,phase=i,lag=lag,model=m,peak=peaks[i,l],peak_pred=pp[l],peak_rel=abs(pp[l]-peaks[i,l])/peaks[i,l],wave_rel=abs(pred[i,l]-truth[i,l]).max()/peaks[i,l]))
    stats={}
    for mod in ['phase','shift','mean','discharge']:
        c=[v for v in choices if v['model']==mod];rs=[v for v in rows if v['model']==mod]
        stats[mod]=dict(n=len(c),correct=sum(v['match'] for v in c),regretmean=np.mean([v['regret'] for v in c]),regretmax=max(v['regret'] for v in c),peakmean=np.mean([v['peak_rel'] for v in rs]),peakmax=max(v['peak_rel'] for v in rs),wavemean=np.mean([v['wave_rel'] for v in rs]),wavemax=max(v['wave_rel'] for v in rs))
        for tag in sorted({v['flow'] for v in c}):
            cc=[v for v in c if v['flow']==tag];rr=[v for v in rs if v['flow']==tag]
            flows.append(dict(flow=tag,model=mod,correct=sum(v['match'] for v in cc),regretmax=max(v['regret'] for v in cc),peakmean=np.mean([v['peak_rel'] for v in rr]),wavemean=np.mean([v['wave_rel'] for v in rr])))
    stats['mesh']=dict(changed=sum(v['changed'] for v in mesh),mean=np.mean([v['mean_peak_rel'] for v in mesh]),maximum=max(v['max_peak_rel'] for v in mesh))
    stats['applied']=dict(n=len(physical),max_sup=max(v['identity_sup'] for v in physical))
    for name,obj in [('errors',rows),('choices',choices),('mesh',mesh),('identity',physical),('flows',flows)]:write_csv(folder/(name+'.csv'),obj)
    (folder/'summary.json').write_text(json.dumps(stats,indent=2));return stats
if __name__=='__main__':print(json.dumps(score(),indent=2))
