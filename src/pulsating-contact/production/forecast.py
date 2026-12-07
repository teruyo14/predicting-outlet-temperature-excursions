from pathlib import Path
import sys,subprocess,shutil
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parents[1];code=p/'bundle/code';sys.path.insert(0,str(code))
from design import CASES,BY_ID,configure
cache=p/'build/cache'
if len(sys.argv)>1:
    c=BY_ID[sys.argv[1]];flow=configure(c,cache)
    import predict
    predict.orbit(flow,16,64)
    dest=p/'bundle/forecasts'/(c['id']+'.npz')
    y=predict.flowtrace(flow)
    predict.atomic(dest,steps=y)
else:
    for flow_id,c in {c['flow_id']:c for c in CASES}.items():
        if not c['steady']:
            old=p.parent/'revision74/build/cache'/f'A{c["width"]}_P{c["period"]}_Re15_E45_H35_R{c["rotation"]:+d}'/'orbits'
            dest=cache/flow_id/'orbits';dest.mkdir(parents=True,exist_ok=True)
            f=old/f'A{c["width"]}_P{c["period"]}_R{c["rotation"]:+d}_h16_n64.npz'
            shutil.copyfile(f,dest/f.name)
    def work(c):
        subprocess.run([sys.executable,__file__,c['id']],check=True)
        print('forecast',c['id'],flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work,CASES))
