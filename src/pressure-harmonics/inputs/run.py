import argparse, json, os, subprocess, sys, tempfile, time, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from design import TOTAL
from records import ROOT,ANCHORS,digest,check_lock,emit,grids_cases,read,where
from score74 import append_rows,finish,save_rows,score_case

def run(storage,cache,batch):
    if not 1<=batch<=10:raise ValueError('batch must be 1..10')
    run=check_lock()
    # Include the dispatcher, comparison and persistence logic in the checkpoint identity.
    import hashlib
    version=hashlib.sha256((run+''.join(digest(p) for p in sorted((ROOT/'code').glob('*.py')))).encode()).hexdigest()
    store=storage/'checkpoints'/version;cache.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix='scores-',dir=cache))
    import cupy as cp, scipy
    device=cp.cuda.runtime.getDeviceProperties(0)['name']
    hardware=dict(device=device.decode() if isinstance(device,bytes) else str(device),python=sys.version,numpy=np.__version__,
                  scipy=scipy.__version__,cupy=cp.__version__,driver=int(cp.cuda.runtime.driverGetVersion()),runtime=int(cp.cuda.runtime.runtimeGetVersion()))
    pairs=grids_cases();start=time.monotonic()
    emit(stage='保存済み履歴を検証中',device=hardware['device'])
    valid={(g,c['id'],i) for g,c in pairs for i in range(16) if read(where(store,g,c,i),version,g,c,i) is not None}
    done=len(valid)*10;emit(done=done,restored=done,total=TOTAL,stage='再開位置を確認')
    for g,c in pairs:
        missing={i for i in range(16) if (g,c['id'],i) not in valid}
        if not missing:continue
        emit(stage='計算プロセスを準備中',grid=g,case=c['id'],phase='–')
        args=[sys.executable,'-u',str(ROOT/'code/worker74.py'),'--store',str(store),'--cache',str(cache),'--grid',g,'--case',c['id'],'--run',version,'--batch',str(batch)]
        proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                if line.startswith('@R74 '):
                    evt=json.loads(line[5:])
                    if evt.get('action')=='commit' and evt['phase'] in missing:
                        missing.remove(evt['phase']);done+=10;evt['done']=done
                    emit(**evt)
                else:print(line,end='',flush=True)
            if proc.wait()!=0:raise RuntimeError(f'計算が停止しました {g} {c["id"]}。同じ保存先で再開できます。')
        finally:
            if proc.poll() is None:proc.terminate();proc.wait()
    emit(stage='全直接波形を採点・再検証中',grid='',case='',phase='–')
    rows=defaultdict(list);cert=[];mesh=[];main={};raw=[]
    for g,c in pairs:
        data=[]
        for i in range(16):
            p=where(store,g,c,i);v=read(p,version,g,c,i)
            if v is None:raise ValueError(f'Incomplete or damaged: {p}')
            y,audit=v;data.append(y);raw.append((p,'raw/'+str(p.relative_to(store))))
            if audit.size:cert.append(dict(kind='native',grid=g,case=c['id'],error=float(abs(y[5]-audit).max()),tolerance=3e-8))
        block,err,P=score_case(g,c,np.stack(data));append_rows(rows,block)
        cert.append(dict(kind='superposition',grid=g,case=c['id'],error=err,tolerance=3e-9))
        if g=='gpu32' and c['fine']:main[c['id']]=P
        elif g=='gpu48':
            coarse=main[c['id']]
            for i in range(16):
                delta=abs(coarse[i]-P[i])/P[i]
                mesh.append(dict(case=c['id'],phase=i,winner_changed=int(P[i].argmax()!=coarse[i].argmax()),
                                 mean_relative=delta.mean(),max_relative=delta.max()))
    assert len(raw)*10==TOTAL and len(cert)==84 and len(mesh)==256 and len(rows['peak_age'])==11520 and len(rows['rank'])==4*1280
    finish(root,rows,pairs);save_rows(root/'validation.csv',cert);save_rows(root/'mesh.csv',mesh)
    passed=all(s['error']<=s['tolerance'] for s in cert)
    (root/'environment.json').write_text(json.dumps(dict(**hardware,histories=TOTAL,session_seconds=time.monotonic()-start,
        forecast_sha256=run,run=version,validation_passed=passed),indent=2))
    target=storage/('Rotating_Duct_R74_GPU_Results.zip' if passed else 'Rotating_Duct_R74_GPU_Diagnostics.zip')
    temp=target.with_suffix(f'.{os.getpid()}.tmp')
    emit(stage='返却用ZIPを作成中')
    entries=raw+[(p,'scores/'+p.name) for p in sorted(root.iterdir()) if p.is_file()]+[(ROOT/'LOCK.json','LOCK.json'),(ROOT/'PROTOCOL.md','PROTOCOL.md')]
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p,name in entries:z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        z.writestr('MANIFEST.sha256',''.join(digest(p)+'  '+name+'\n' for p,name in entries))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise IOError('返却ZIPのCRC不一致')
    os.replace(temp,target)
    emit(stage='完了・返却ZIPを保存' if passed else '数値検算が不合格・診断ZIPを保存',done=TOTAL,archive=str(target))
    if not passed:raise RuntimeError(f'Numerical gate failed: {target}')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('storage',type=Path);ap.add_argument('cache',type=Path);ap.add_argument('batch',type=int)
    args=ap.parse_args();run(args.storage,args.cache,args.batch)
