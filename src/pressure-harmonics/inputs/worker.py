import argparse, hashlib, os
from pathlib import Path
import numpy as np
from context74 import configure
from design import BY_ID,COMMANDS
from records import ANCHORS,commit,emit,read,where

def calculate(engine, flow, grid, device, phase, batch):
    out=[]; offset=0
    while offset<len(COMMANDS):
        n=min(batch,len(COMMANDS)-offset)
        try:
            out.append(engine.traces(flow,grid,device,[phase]*n,COMMANDS[offset:offset+n]))
            offset+=n
        except engine.xp.cuda.memory.OutOfMemoryError:
            if n==1:raise
            engine.xp.get_default_memory_pool().free_all_blocks();batch=max(1,n//2)
            emit(stage=f'GPUメモリに合わせてバッチを{batch}本へ縮小')
    return np.concatenate(out)
def work(args):
    case=BY_ID[args.case];flow=configure(case,args.cache)
    import gpu
    from reference import coefficients,cpu_trace
    p=lambda i:where(args.store,args.grid,case,i)
    todo=[i for i in range(16) if read(p(i),args.run,args.grid,case,i) is None]
    if not todo:return
    emit(stage='周期速度場と熱輸送係数を準備中')
    cf=coefficients(flow,args.grid)
    engine=gpu.Backend(); device=engine.prepared(cf)
    for i in todo:
        emit(stage='GPUで直接積分中',phase=i,action='phase')
        y=calculate(engine,flow,args.grid,device,i,args.batch)
        audit=np.array([],dtype=np.float64)
        if case['id'] in ANCHORS and i==3:
            emit(stage='同条件のネイティブCPU直接積分を照合中')
            audit=cpu_trace(flow,args.grid,cf,i,.75)
        commit(p(i),run=args.run,grid=args.grid,case=case['id'],phase=i,y=y,native=audit,sha=hashlib.sha256(y.tobytes()+audit.tobytes()).hexdigest())
        if read(p(i),args.run,args.grid,case,i) is None:raise IOError('保存直後のチェックポイント検証に失敗')
        emit(action='commit',phase=i,stage='10本の直接積分を検証・保存')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['store','cache','grid','case','run']:ap.add_argument('--'+k,required=True)
    ap.add_argument('--batch',type=int,required=True);work(ap.parse_args())
