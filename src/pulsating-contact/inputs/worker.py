import argparse
import numpy as np
from design import BY_ID,COMMANDS,configure,phases
from storage import audit_required,commit,emit,path,read

def calculate(engine,flow,grid,device,i,batch):
    out=[];offset=0
    while offset<len(COMMANDS):
        n=min(batch,len(COMMANDS)-offset)
        try:
            out.append(engine.traces(flow,grid,device,[i]*n,COMMANDS[offset:offset+n]))
        except engine.xp.cuda.memory.OutOfMemoryError:
            if n==1:raise
            engine.xp.get_default_memory_pool().free_all_blocks();batch=max(1,n//2)
            emit(stage=f'GPUメモリに合わせてバッチを{batch}本へ縮小')
            continue
        offset+=n
    return np.concatenate(out)

def work(args):
    c=BY_ID[args.case];flow=configure(c,args.cache)
    from gpu import Backend
    from reference import coefficients,cpu_trace
    def dest(i):return path(args.store,args.grid,c,i)
    todo=[i for i in phases(c) if read(dest(i),args.run,args.grid,c,i) is None]
    if not todo:return
    emit(stage='流れ場・熱輸送係数を準備中')
    cf=coefficients(flow,args.grid);engine=Backend();device=engine.prepared(cf)
    for i in todo:
        emit(stage='GPUで直接積分中',phase=i)
        y=calculate(engine,flow,args.grid,device,i,args.batch)
        audit=np.array([],dtype=np.float64)
        if audit_required(c,i):
            emit(stage='CPU独立実装と同じ入力を照合中')
            audit=cpu_trace(flow,args.grid,cf,i,.75)
        commit(dest(i),args.run,args.grid,c,i,y,audit)
        if read(dest(i),args.run,args.grid,c,i) is None:raise IOError(str(dest(i)))
        emit(action='commit',phase=i,stage='10本の直接波形を検証・保存')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['store','cache','grid','case','run']:a.add_argument('--'+k,required=True)
    a.add_argument('--batch',type=int,required=True);work(a.parse_args())
