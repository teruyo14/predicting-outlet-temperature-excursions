from pathlib import Path
import io,zipfile,numpy as np
root=Path('build/original')
out={}
with zipfile.ZipFile(root/'base/gpu/PRFluids_Delay_GPU_results.zip') as z:
 for r in [-4,-2.5,2.5,4]:
    for kind in ['DC','RC']:
      rows=[]
      for port in ['up','down']:
        name=f'160x112x56_R{r:g}_C0.6_{port}_-1.npz'
        with np.load(io.BytesIO(z.read(name)) if kind=='DC' else root/'science/ports'/f'R{r:g}_{port}.npz') as a:
          rows.append(np.interp(np.arange(53)*.2,a['time'],a['g'],right=0.))
      out[kind+str(r)]=np.diff(rows,axis=1)/.15
np.savez_compressed('experiment/inputs/plant_impulses.npz',**out)

