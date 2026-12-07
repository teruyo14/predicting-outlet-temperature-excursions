"""Secondary output from the immutable step forecasts: earliest sampled negative local minimum."""
from score import *
from scipy.signal import find_peaks
def first(y):
    ids=find_peaks(-y)[0];ids=ids[y[ids]<0]
    if not len(ids): raise ValueError('No sampled negative local minimum')
    return int(ids[0])
def analyse(grid='medium',folder=None):
    rows=[];pairs=[]
    for f in FLOWS:
        with np.load(OUT/'prediction'/(key(f)+'.npz')) as z:pred=z['steps']
        with np.load(OUT/'reference'/grid/(key(f)+'.npz')) as z:reference=z['steps']
        for i,(x,y) in enumerate(zip(pred,reference)):
            k,l=first(x),first(y);rows.append(dict(aspect=f[0],period=f[1],rotation=f[2],phase=i,pred=k/SAMPLE,direct=l/SAMPLE,error=abs(k-l)/SAMPLE))
    for hi,lo in zip(rows[16:],rows):
        if hi['rotation']!=4 or (hi['aspect'],hi['period'],hi['phase'])!=(lo['aspect'],lo['period'],lo['phase']):continue
        dp=hi['pred']-lo['pred'];dr=hi['direct']-lo['direct']
        pairs.append(dict(aspect=lo['aspect'],period=lo['period'],phase=lo['phase'],pred=dp,direct=dr,match=int(np.sign(dp)==np.sign(dr))))
    folder=Path(folder or OUT/'scores'/'first_arrival');folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'step_first_min.csv',rows);write_csv(folder/'step_rotation_pairs.csv',pairs);stats={}
    for tag,ph in [('primary',set(range(0,16,4))),('all',set(range(16)))]:
        v=[x for x in rows if x['phase'] in ph];u=[x for x in pairs if x['phase'] in ph]
        stats[tag]=dict(n=len(v),within_one=sum(x['error']<=1/SAMPLE for x in v),max_time_error=max(x['error'] for x in v),order_hits=sum(x['match'] for x in u),n_pairs=len(u),min_gap=min(x['direct'] for x in u),max_gap=max(x['direct'] for x in u),max_gap_error=max(abs(x['pred']-x['direct']) for x in u))
    (folder/'step_summary.json').write_text(json.dumps(stats,indent=2));return stats
if __name__=='__main__':
    print(analyse(),flush=True)
    flow=(3,2,4)
    for grid in ('gpu32','gpu48'):
        y=cpu_trace(flow,grid,coefficients(flow,grid),0,END+1)
        atomic(OUT/'ties'/(grid+'_single_first.npz'),waves=y[None,:],phase=0,lags=np.array([END+1]),flow=flow,grid=grid)
        print(grid,first(y)/SAMPLE,flush=True)
