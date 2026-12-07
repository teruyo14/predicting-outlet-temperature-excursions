from pathlib import Path
import json,sys
r=Path(__file__).resolve().parents[1];base=r/'bundle';sys.path.insert(0,str(base/'code'))
from design import CASES
from records import digest
names=['PROTOCOL.md']+['code/'+n for n in ['design.py','context74.py','orbit.py','mac.py','predict.py','reference.py','gpu.py','kernels.cu','direct.cpp']]+['forecasts/'+c['id']+'.npz' for c in CASES]
with (base/'LOCK.json').open('x') as stream:
    json.dump(dict(cases=CASES,sha256={n:digest(base/n) for n in names}),stream,indent=2)
print(digest(base/'LOCK.json'))
