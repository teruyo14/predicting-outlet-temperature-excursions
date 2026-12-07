"""Consequence of reusing the matched sinusoid's reference-optimal lag under two-harmonic forcing."""
from pathlib import Path
import io,zipfile,numpy as np,pandas as pd
D=Path(__file__).resolve().parent;O=D/'derived'
p=pd.read_csv(O/'harmonic_pairs.csv');menu=[.25,.375,.5,.625,.75,.875,1.,1.25,1.5];rows=[]
with zipfile.ZipFile(D/'Rotating_Duct_R74_GPU_Results.zip') as z:
 for v in p.itertuples():
    tag=v.paired_case.replace('H*','H35');i=v.phase
    with np.load(io.BytesIO(z.read(f'raw/gpu32/{tag}/phase{i:02d}.npz'))) as a:amp=np.max(abs(a['y'][1:]),axis=1)
    j=menu.index(v.best_sine);k=menu.index(v.pred_harmonic);best=amp.max()
    rows.append(dict(case=tag,phase=i,ref_sine=v.best_sine,ref_two=v.best_harmonic,model_two=v.pred_harmonic,
                     reuse_loss=1-amp[j]/best,phase_model_loss=1-amp[k]/best))
a=pd.DataFrame(rows);a.to_csv(O/'harmonic_transfer.csv',index=False)
print('changed',sum(a.ref_sine!=a.ref_two),'positive_reuse_loss',sum(a.reuse_loss>1e-12),'over1%',sum(a.reuse_loss>.01),'over5%',sum(a.reuse_loss>.05),'mean/max reuse loss',a.reuse_loss.mean(),a.reuse_loss.max())
print(a.loc[a.reuse_loss.idxmax()].to_dict())
