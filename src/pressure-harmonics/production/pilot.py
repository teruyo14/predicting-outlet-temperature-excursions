import sys,time,tempfile
from pathlib import Path
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'bundle/code'))
from design import CASES
from records import check_lock
from context74 import configure
identity=check_lock();flow=configure(CASES[-1],base/'build/cache')
import reference as ref
ref.GRIDS['local8']=(8,40,2,16,64,64,128)
for grid in ['local8','coarse']:
 t=time.monotonic();cf=ref.coefficients(flow,grid)
 for j in range(3):ref.cpu_trace(flow,grid,cf,j,.75)
 print(grid,round(time.monotonic()-t,2),'seconds: coefficients and three CPU integrations',flush=True)
