"""Secondary timing and start-phase sensitivity. No waveforms are refitted."""
from score import *
def timing():
    doc,d=lock();stats={};ages=[];phase_errors=[]
    for row in doc['rows']:
        flow=tuple(row['flow']);p=flow[1];tag=key(flow)
        with np.load(OUT/'reference/medium'/row['file']) as z:y=pulses(z['steps'],p,'phase')
        with np.load(OUT/'prediction'/row['file']) as z:
            pred=z['phase'];correct=np.abs(y).max(-1);choice=np.abs(pred).max(-1).argmax(-1)
            for i in (0,4,8,12):
                for j,l in enumerate(LAGS):
                    direct=abs(y[i,j]).argmax()/SAMPLE;est=abs(pred[i,j]).argmax()/SAMPLE
                    ages.append(dict(flow=tag,phase=i,lag=l,t_direct=direct,t_model=est,error=abs(direct-est),boundary=int(direct==END)))
                for shift in (-1,0,1):
                    j=choice[(i+shift)%PHASES];phase_errors.append(dict(flow=tag,phase=i,shift=shift,choice=LAGS[j],correct=int(j==correct[i].argmax()),regret=1-correct[i,j]/correct[i].max()))
    out=OUT/'scores'/'sensitivity';out.mkdir(parents=True,exist_ok=True);write_csv(out/'ages.csv',ages);write_csv(out/'uncertain_phase.csv',phase_errors)
    e=[x['error'] for x in ages];stats['peak_age']=dict(n=len(e),median=np.median(e),mean=np.mean(e),max=max(e),within_one_sample=int(sum(v<=1/SAMPLE for v in e)),at_window_end=sum(x['boundary'] for x in ages))
    for k in (-1,0,1):
        v=[x for x in phase_errors if x['shift']==k];stats[str(k)]=dict(hits=sum(x['correct'] for x in v),mean_regret=np.mean([x['regret'] for x in v]),max_regret=max(x['regret'] for x in v))
    (out/'summary.json').write_text(json.dumps(stats,indent=2));return stats
if __name__=='__main__':
    print(score(allphase=True,folder=OUT/'scores'/'medium_all')['phase']);print(timing())
