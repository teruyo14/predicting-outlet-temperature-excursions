import argparse,datetime,hashlib,json,os,subprocess,sys,tempfile,time,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from design import TOTAL,pairs,phases,LAGS
from storage import ROOT,sha,verify,path,read,emit
from score import fields,score_case,interactions,first_max,save_csv,summary

def worker(store,cache,g,c,run,batch,missing,done):
    args=[sys.executable,'-u',str(ROOT/'code/worker.py'),'--store',str(store),'--cache',str(cache),'--grid',g,'--case',c['id'],'--run',run,'--batch',str(batch)]
    with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
        for line in proc.stdout:
            if not line.startswith('@R80 '):print(line,end='',flush=True);continue
            evt=json.loads(line[5:])
            if evt.get('action')=='commit':
                missing.remove(evt['phase']);done+=10;evt['done']=done
            emit(**evt)
        if proc.wait() or missing:raise RuntimeError(f'{g} {c["id"]} で停止。保存済み位相から再開可。')
    return done

def collect(store,cache,storage,run,hardware):
    out=Path(tempfile.mkdtemp(prefix='scores-',dir=cache));data={};rows=defaultdict(list);cert=[];raw=[]
    for g,c in pairs():
        batch=[]
        for i in phases(c):
            q=path(store,g,c,i);loaded=read(q,run,g,c,i)
            if loaded is None:raise ValueError(f'波形が欠損 {q}')
            y,check=loaded;batch.append(y);raw.append((q,'raw/'+str(q.relative_to(store))))
            if check.size:
                cert.append(dict(**fields(g,c),kind='native_phase_'+str(i),error=float(abs(y[1+LAGS.index(.75)]-check).max()),tolerance=3e-8))
        arr=score_case(g,c,np.stack(batch),rows,cert);data[g,c['id']]=arr
        if g=='gpu48':
            coarse=data['gpu32',c['id']][0];fine=arr[0];a=first_max(coarse);b=first_max(fine)
            for i in phases(c):
                rows['mesh'].append(dict(**fields(g,c),phase=i,main_choice=LAGS[a[i]],fine_choice=LAGS[b[i]],
                    main_choice_loss_on_fine=1-fine[i,a[i]]/max(fine[i]),max_relative_peak_change=float(abs(coarse[i]/fine[i]-1).max())))
    interactions(data,pairs(),rows['interactions'])
    assert len(raw)*10==TOTAL and len(rows['window'])==TOTAL//10
    assert len(rows['pulses'])==9*len(rows['choices']) and len(rows['interactions'])==(8+4)*16*2*2*2
    passed=all(r['error']<=r['tolerance'] for r in cert)
    for name,values in rows.items():save_csv(out/(name+'.csv'),values)
    save_csv(out/'verification.csv',cert)
    (out/'summary.json').write_text(json.dumps(summary(rows),indent=2))
    (out/'environment.json').write_text(json.dumps(dict(**hardware,run=run,histories=TOTAL,validation_passed=passed),indent=2))
    target=storage/('R80_Conjugate_Pulsation_Results.zip' if passed else 'R80_Conjugate_Pulsation_Diagnostics.zip')
    entries=raw+[(f,'scores/'+f.name) for f in sorted(out.iterdir())]
    spec=json.loads((ROOT/'LOCK.json').read_text())
    entries+=[(ROOT/n,'inputs/'+n) for n in [*spec['files'],'LOCK.json']]
    tmp=target.with_suffix('.'+str(os.getpid())+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f,n in entries:z.write(f,n,compress_type=zipfile.ZIP_STORED if f.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        z.writestr('MANIFEST.sha256',''.join(sha(f)+'  '+n+'\n' for f,n in entries))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise IOError('ZIP checksum')
    os.replace(tmp,target)
    return target,passed

def run(storage,cache,batch):
    if not 1<=batch<=10:raise ValueError(batch)
    lock=verify();store=storage/'checkpoints'/lock;cache.mkdir(parents=True,exist_ok=True)
    import cupy as cp,scipy
    name=cp.cuda.runtime.getDeviceProperties(0)['name']
    hardware=dict(device=name.decode() if isinstance(name,bytes) else str(name),driver=int(cp.cuda.runtime.driverGetVersion()),
              cuda=int(cp.cuda.runtime.runtimeGetVersion()),numpy=np.__version__,scipy=scipy.__version__,cupy=cp.__version__,python=sys.version)
    start=time.monotonic();emit(stage='GPUの短い実計算をCPUの既知波形と照合中')
    probe=cache/'gpu_preflight.json'
    cmd=[sys.executable,'-u',str(ROOT/'code/preflight.py'),str(cache),str(probe)]
    if subprocess.run(cmd).returncode:
        raise RuntimeError('初期のGPU照合が停止しました。直前の診断とGPU設定を確認してください。')
    hardware['preflight']=json.loads(probe.read_text())
    emit(stage='既存チェックポイントを照合中')
    ready={(g,c['id'],i) for g,c in pairs() for i in phases(c) if read(path(store,g,c,i),lock,g,c,i) is not None}
    done=10*len(ready);emit(stage='再開位置を確認',done=done,restored=done)
    for g,c in pairs():
        missing={i for i in phases(c) if (g,c['id'],i) not in ready}
        if missing:
            emit(stage='計算開始',case=c['id'],grid=g,phase='–')
            done=worker(store,cache,g,c,lock,batch,missing,done)
    assert done==TOTAL;emit(stage='全波形を再検証・対比較・ZIP作成中')
    hardware['this_session_seconds']=time.monotonic()-start
    target,passed=collect(store,cache,storage,lock,hardware)
    emit(stage='完了' if passed else '数値検算不合格：診断ZIPを返送',archive=str(target),done=TOTAL,passed=passed)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('storage',type=Path);ap.add_argument('cache',type=Path);ap.add_argument('batch',type=int)
    args=ap.parse_args();run(args.storage,args.cache,args.batch)
