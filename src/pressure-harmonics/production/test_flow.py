"""Exercise the rendered notebook cell + real dispatcher, checkpoint/validation/scoring with fixture histories."""
import contextlib,hashlib,io,json,os,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
b=Path(__file__).resolve().parents[1]; env=b/'bundle'
sys.path.insert(0,str(env/'code'))
from records import check_lock,grids_cases,read,where,commit,ANCHORS,digest
from design import COMMANDS
from score74 import pulses
from types import SimpleNamespace,ModuleType
ipd=ModuleType("IPython.display");ipd.HTML=lambda s:SimpleNamespace(data=s)
ipy=ModuleType("IPython");ipy.display=ipd;sys.modules["IPython"]=ipy;sys.modules["IPython.display"]=ipd
class Handle:
 def update(self,v): frames.append((time.monotonic(),v.data))
def capture(x,display_id=False):
 frames.append((time.monotonic(),x.data))
 return None if fallback else Handle()
ipd.display=capture;ipd.clear_output=lambda **k:None
identity=check_lock()
version=hashlib.sha256((identity+''.join(digest(p) for p in sorted((env/'code').glob('*.py')))).encode()).hexdigest()
with tempfile.TemporaryDirectory() as name:
 d=Path(name);WORK=d/'inputs';STORAGE=d/'drive';STORAGE.mkdir()
 with zipfile.ZipFile(b/'release/R74_Colab_Inputs.zip') as z:z.extractall(WORK)
 hook=d/'sitecustomize.py'
 hook.write_text("""import os,sys,types,time,numpy as np
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,os.environ['R74_FIXTURE_CODE'])
from design import CASES,COMMANDS
from score74 import pulses
runtime=types.SimpleNamespace(getDeviceProperties=lambda i:{'name':'fixture'},driverGetVersion=lambda:0,runtimeGetVersion=lambda:0)
sys.modules['cupy']=types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime),__version__='fixture')
@lru_cache(None)
def folded():
 case=next(c for c in CASES if c['id']==Path(os.environ['R74_CACHE']).name)
 with np.load(Path(os.environ['R74_FIXTURE_CODE']).parent/'forecasts'/(case['id']+'.npz')) as z:step=z['phase']
 return np.concatenate([step[:,None,:],pulses(step,case['period'],'phase')],axis=1)
class Backend:
 def prepared(self,cf):return cf
 def traces(self,flow,grid,device,phases,lags):
  if os.environ.get('R74_FIXTURE_FAIL'):raise RuntimeError('intentional fixture stop')
  flag=Path(os.environ['R74_FIXTURE_FLAG'])
  if not flag.exists():flag.touch();time.sleep(5.8)
  return np.stack([folded()[i,COMMANDS.index(l)] for i,l in zip(phases,lags)])
sys.modules['gpu']=types.SimpleNamespace(Backend=Backend)
sys.modules['reference']=types.SimpleNamespace(coefficients=lambda *a:0,cpu_trace=lambda flow,g,cf,i,l:folded()[i,COMMANDS.index(l)])
""")
 os.environ.update(PYTHONPATH=str(d),R74_FIXTURE_CODE=str(WORK/'code'),R74_FIXTURE_FLAG=str(d/'delayed'))
 store=STORAGE/'checkpoints'/version
 for g,c in grids_cases():
  with np.load(WORK/'forecasts'/(c['id']+'.npz')) as z:st=z['phase']
  y=np.concatenate([st[:,None,:],pulses(st,c['period'],'phase')],axis=1)
  for i in range(16):
   p=where(store,g,c,i);audit=y[i,5] if c['id'] in ANCHORS and i==3 else np.array([],np.float64)
   commit(p,run=version,grid=g,case=c['id'],phase=i,y=y[i],native=audit,sha=hashlib.sha256(y[i].tobytes()+audit.tobytes()).hexdigest())
 g,c=grids_cases()[0];p=where(store,g,c,3);p.write_bytes(b'broken');where(store,g,c,0).unlink()
 nb=json.loads((b/'release/R74_Rotating_Duct_12800_Colab.ipynb').read_text())
 call=''.join(next(c['source'] for c in nb['cells'] if c['id']=='compute'))
 frames=[];fallback=False;BATCH=4;exec(call)
 assert any('12,780/12,800' in s for _,s in frames)
 waits=[t for t,s in frames if 'GPUで直接積分中' in s and '12,780/12,800' in s]
 assert max(waits)-min(waits)>=4.9
 with zipfile.ZipFile(result) as z:
  assert z.testzip() is None and len([n for n in z.namelist() if n.startswith('raw/')])==1280
  assert json.loads(z.read('scores/environment.json'))['validation_passed']
  for line in z.read('MANIFEST.sha256').decode().splitlines():
   h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
 frames=[];fallback=True;BATCH=7;exec(call)
 assert any('再利用 12,800 本' in s for _,s in frames)
 p.unlink();os.environ['R74_FIXTURE_FAIL']='1';frames=[]
 try:exec(call)
 except RuntimeError:pass
 else:raise AssertionError('failure not propagated')
 assert any('停止・ログを確認' in s for _,s in frames)
print('PASS: mounted input package; notebook progress and 5s heartbeat; real scoring and export of 12800 fixture histories; corrupt/missing recovery; full restart with new batch; failure display and logs.')
