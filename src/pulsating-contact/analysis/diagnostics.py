"""Print paired diagnostics and regenerate Figure 11 tables after rescore.py."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def inspect(scores, archive, refinement, output):
    output.mkdir(exist_ok=True, parents=True)
    interaction=pd.read_csv(scores/'interactions.csv').query("observable=='fixed_0.75'")
    choices=pd.read_csv(scores/'choices.csv').query("not steady and not anchor")
    pulses=pd.read_csv(scores/'pulses.csv').query("not steady and not anchor and model=='material_phase'")
    lobe=pd.read_csv(scores/'lobe.csv')
    keys=['grid','width','period','rotation','capacity','phase']
    paired=pulses.query('resistance>0').merge(pulses.query('resistance==0')[keys+['lag','direct']],on=keys+['lag'],suffixes=('','_zero'),validate='many_to_one')
    paired['ratio']=paired.direct/paired.direct_zero
    choices0=choices.query("model=='material_phase' and resistance==0")
    ca=choices.query("model=='material_phase' and resistance>0").merge(choices0[keys+['best']],on=keys,suffixes=('','_zero'),validate='many_to_one')
    print('Direct optimum changed relative to perfect contact:',(ca.best!=ca.best_zero).groupby(ca.grid).sum().to_dict())
    print('Individual-pulse increases:',paired.loc[paired.ratio>1,['grid','case','phase','lag','ratio']].to_string(index=False))
    phase=interaction.query("grid=='gpu48'")
    phase[['phase','case','capacity','resistance','pulsatile_retained_fraction','steady_retained_fraction']].to_csv(output/'material_phase_retention.csv',index=False)
    ex=phase.query("width==4 and rotation==-4 and period==2 and resistance==.5")
    ex[['phase','capacity','interaction','predicted']].to_csv(output/'material_phase_interaction.csv',index=False)
    for g,x in interaction.groupby('grid'):
        print(g,'primary I range',x.interaction.min(),x.interaction.max(),'D range',x.fractional_difference.min(),x.fractional_difference.max())
        print('retention by capacity and resistance',x.groupby(['capacity','resistance']).pulsatile_retained_fraction.agg(['mean','min','max']).to_string())
    sel=choices.query("grid=='gpu48' and resistance>0")
    for k,x in sel.groupby('model'):
        print(k,'exact',x.exact.sum(),'within 1%',(x.loss<=.01+1e-12).sum(),'MAPE',x.mean_are.mean(),'worst loss',x.loss.max())
    x=pulses.query("grid=='gpu48' and resistance>0").merge(lobe,on=['case','grid','model','phase','lag'],validate='one_to_one')
    t=(x.time_hat-x.time_ref).abs()
    print('Timing: within one tick',sum(t<=1/64),'over 0.5',sum(t>.5),'with flipped sign',sum((t>.5)&x.sign_flip),'eligible sign bound',sum(x.gap>2*x.e))
    # This case maximizes both the interval-selection loss and the time-to-peak error.
    worst=x.loc[t.idxmax()];k=worst['case'];start=int(worst.phase);lag=worst.lag
    assert (k,start,lag)==('A2_P2_pulse_R+4_C120_RC050',7,1.5)
    with ZipFile(archive) as z:
        with np.load(io.BytesIO(z.read(f'raw/gpu48/{k}/phase{start:02}.npz'))) as f:direct=f['y'][9]
        with np.load(io.BytesIO(z.read(f'inputs/forecasts/{k}.npz'))) as f:step=f['steps']
    n=round(lag*64);ret=(start+round(lag*16/2))%16
    pred=step[start].copy();pred[n:]-=step[ret,:-n]
    pd.DataFrame(dict(t=np.arange(len(direct))/64,direct=direct,projection=pred)).to_csv(output/'material_phase_pulse.csv',index=False)
    with np.load(refinement) as z:
        a,b=z['rc0'],z['rc025']
        pd.DataFrame(dict(t=z['t'],rc0=a,rc025=b)).to_csv(output/'material_phase_exception.csv',index=False)
    print('Post hoc fine-grid ratio',abs(b).max()/abs(a).max())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['scores','archive','refinement','output']:p.add_argument(name,type=Path)
    a=p.parse_args();inspect(a.scores,a.archive,a.refinement,a.output)
