"""Secondary flow-only ablation. Preserve bulk pulsation but fix the normalized velocity profiles."""
from unittest.mock import patch
import predict as predictor
from predict import *
def forecast_one(flow):
    lam,ax,b,U,C,W=predictor.modes(flow)
    with np.load(path(flow,16,64)) as z:q=z['u'].mean(axis=(1,2))
    scale=(q/q.mean())[:,None,None]
    basis=(lam,ax,b,scale*U.mean(0),scale*C.mean(0),np.broadcast_to(np.average(W,axis=0,weights=q),W.shape))
    with patch.object(predictor,'modes',return_value=basis):y=predictor.flowtrace(flow)
    dest=OUT/'discharge'/(key(flow)+'.npz');waves=pulses(y,flow[1],'phase');atomic(dest,steps=y,pulses=waves)
    return dict(flow=flow,file=dest.name,sha=sha(dest),choice=abs(waves).max(-1).argmax(1).tolist())
def verify():
    f=OUT/'discharge_lock.json';d=json.loads(f.read_text());assert sha(f)==(OUT/'discharge_lock.sha256').read_text().split()[0] and d['primary']==lock()[1]
    assert sha(Path(__file__))==d['source']
    for v in d['rows']:assert sha(OUT/'discharge'/v['file'])==v['sha']
    return d
if __name__=='__main__':
    doc,d=lock();p=OUT/'discharge_lock.json';assert not p.exists()
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(forecast_one,FLOWS))
    with p.open('x') as fp:json.dump(dict(primary=d,source=sha(Path(__file__)),rows=rows),fp,indent=2)
    (OUT/'discharge_lock.sha256').write_text(sha(p)+'  discharge_lock.json\n');print('secondary lock',sha(p))
