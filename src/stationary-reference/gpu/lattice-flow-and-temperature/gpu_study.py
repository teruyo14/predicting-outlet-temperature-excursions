"""Production FP64 A100 experiment. Output directories are scoped to source/config hashes."""
from flow import gpu_engine,solve
from matched_flow import matched
from explicit_heat import explicit
from thermal import limits,save_csv
from verify import parity
from pathlib import Path
from hashlib import sha256
import json,platform,sys,zipfile,time,shutil
import numpy as np
from tqdm.auto import tqdm
# Frozen one-wall calibration in the manuscript, fine grid and dt/t0 = 0.0125.
CPU_FIXED_SPEC=1.87*0.32463581161157845

def protocol(mode):
    if mode=='SMOKE':return [(27,12,5,r) for r in (0,4,-4)],[(27,12,5,r,24,12,6) for r in (0,4,-4)]
    if mode!='FULL':raise ValueError(mode)
    basic=[(q,h,n,r) for h,n in [(16,9),(32,17),(48,25),(64,33)] for r in (0,4,-4) for q in (19,27)]
    extra=[(27,64,33,r) for r in (1,1.5,2,2.5,-1,-1.5,-2,-2.5)]
    coarse=[(q,32,17,r,64,32,16) for q in (19,27) for r in (0,4,-4)]
    fine=[(q,h,n,r,96,64,32) for q,h,n,r in basic+extra if h==64]
    weak=[(27,64,33,r) for r in (.03125,-.03125,.0625,-.0625,.125,-.125,.25,-.25,.5,-.5)]
    return basic+extra+weak,coarse+fine
def archive(path,files):
    def digest(p):return sha256(p.read_bytes()).hexdigest()
    tmp=path.with_suffix('.partial.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
        z.writestr('SHA256SUMS.txt',''.join(digest(p)+'  '+p.name+'\n' for p in files))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(path)
def study(base,mode='FULL',engine=None,engine_name='cuda'):
    import scipy
    root=Path(__file__).parent
    src=[root/n for n in ('flow_core.h','flow.cpp','flow_kernel.cu','heat_kernel.cu','flow.py','thermal.py','verify.py','explicit_heat.py','gpu_study.py','matched_flow.py','reflection.py','production.py')]
    inputs,therm=protocol(mode);tag=sha256(b''.join(p.read_bytes() for p in src)+repr((mode,inputs,therm,engine_name)).encode()).hexdigest()[:12]
    out=Path(base)/('rotating_duct_'+mode+'_'+tag);out.mkdir(parents=True,exist_ok=True)
    if engine is None:engine=gpu_engine()
    xp=engine[0]
    meta=dict(mode=mode,backend=engine_name,hash=tag,momentum_cases=len(inputs),thermal_cases=len(therm)+(4 if mode=='FULL' else 0),matched_flow_points=4 if mode=='FULL' else 0,scipy=scipy.__version__,numpy=np.__version__,python=platform.python_version())
    if engine_name=='cuda':
        props=xp.cuda.runtime.getDeviceProperties(0);meta.update(device=props['name'].decode(),cupy=xp.__version__,driver=xp.cuda.runtime.driverGetVersion(),runtime=xp.cuda.runtime.runtimeGetVersion())
    meta['parity']=parity(engine)
    key=lambda q,h,x,r:f'q{q}_h{h}_x{x}_r{r:g}'
    def put(p,**a):
        tmp=p.with_suffix('.pending.npz');np.savez_compressed(tmp,**a);tmp.replace(p)
    for i,params in enumerate(tqdm(inputs,desc="Momentum",unit="flow")):
        q,h,x,r=params;name=key(*params);p=out/(name+'.npz');ch=out/(name+'.checkpoint.npz')
        print(f'Momentum {i+1}/{len(inputs)}  {name}',flush=True)
        if not p.exists():
            u,m=solve(q,h,x,r,engine,perturb=.01,checkpoint=ch);put(p,u=u,meta=json.dumps(m))
        ch.unlink(missing_ok=True)
        flow_meta=json.loads(str(np.load(p)['meta']))
        if flow_meta['axial_variation']>2e-5:
            raise ArithmeticError(f'Axial variation exceeds the fully developed approximation: {name}, {flow_meta["axial_variation"]}')
    matched_cases=[(27,32,17,r,64,32,16) for r in (4,-4)]+[(27,64,33,r,96,64,32) for r in (4,-4)] if mode=='FULL' else []
    for q,h,x,r,*_ in matched_cases:
        name=key(q,h,x,r);p=out/('constantflow_'+name+'.npz')
        if not p.exists():
            ref=json.loads(str(np.load(out/(key(q,h,x,0)+'.npz'))['meta']))
            first=json.loads(str(np.load(out/(name+'.npz'))['meta']))
            u,m=matched(out,q,h,x,r,engine,ref,first,perturb=.01);put(p,u=u,meta=json.dumps(m))
        if json.loads(str(np.load(p)['meta']))['axial_variation']>2e-5:
            raise ArithmeticError(f'Matched-flow axial variation exceeds the fully developed approximation: {name}')
    rows=[];conditions=[]
    for i,(q,h,x,r,nx,nz,ny) in enumerate(tqdm(therm+matched_cases,desc="Single wall",unit="field")):
        op='equal_flow' if i>=len(therm) else 'fixed_pressure'
        name=('constantflow_' if op=='equal_flow' else '')+key(q,h,x,r);p=out/('temperature_'+name+'.npz');ch=out/('temperature_'+name+'.checkpoint.npz')
        print(f'Thermal {i+1}/{len(therm)+len(matched_cases)}  {name}  {nx} x {nz} x {ny}',flush=True)
        if not p.exists():
            u=np.load(out/(name+'.npz'))['u']
            g,ck=explicit(u,(nx,nz,ny,.0125),'gpu' if engine_name=='cuda' else 'cpu',ch)
            assert ck['tail']<1e-5 and ck['energy_integral_trapezoid_error']<2e-4
            put(p,g=g,meta=json.dumps(ck))
        ch.unlink(missing_ok=True)
        a=np.load(p);g=a['g'];ck=json.loads(str(a['meta']))
        conditions.append((q,h,x,r,nx,nz,ny,g,ck,op))
    for q,h,x,r,nx,nz,ny,g,ck,op in conditions:
        baseline=next(a[7].max() for a in conditions if a[:3]==(q,h,x) and a[3]==0)
        edges,waves=limits(g,4.,.0125);power=abs(np.fft.rfft(waves,axis=1))**2
        mismatch=np.linalg.norm(power[0]-power[1])/np.linalg.norm(power[0]);assert mismatch<1e-12
        for code,(one,two,three) in zip('CD',edges):
            for kind,cut in [('fixed',1.87*baseline),('recalibrated',1.87*g.max()),('cpu_absolute',CPU_FIXED_SPEC)]:
                m=1 if one>cut else 2 if two>cut else 3 if three>cut else 'unresolved'
                rows.append(dict(q=q,h=h,period_x=x,R=r,operation=op,thermal_grid=f'{nx}x{nz}x{ny}',code=code,threshold=kind,y=cut,
                  calibration=ck['peak'],M1=one,M2=two,M3_witness=three,min_events=m,power_mismatch=mismatch,thermal_updates=ck['updates']))
    # Same two solid plates at every R. Independently solve both wall sources.
    weak_rs=[0,.03125,-.03125,.0625,-.0625,.125,-.125,.25,-.25,.5,-.5,1,-1,2,-2,4,-4] if mode=='FULL' else [0,4,-4]
    h,x,grid=(64,33,(96,64,32,.0125)) if mode=='FULL' else (12,5,(24,12,6,.0125))
    twin_jobs=[(r,adv,eta) for r in weak_rs for adv in (['upwind','centered'] if abs(r)<=.25 else ['upwind'])
              for eta in ((-1.,1.,.35) if (abs(r) in (.125,4)) else (-1.,1.))]
    twin={};diagnostics=[]
    for r,adv,eta in tqdm(twin_jobs,desc="Two walls",unit="field"):
        name=f'twin_R{r:g}_{adv}_eta{eta:g}';p=out/(name+'.npz');ch=out/(name+'.checkpoint.npz')
        if not p.exists():
            u=np.load(out/(key(27,h,x,r)+'.npz'))['u']
            g,ck=explicit(u,grid,'gpu' if engine_name=='cuda' else 'cpu',ch,wall_mix=eta,centered=(adv=='centered'))
            if ck['tail']>=1e-5 or ck['energy_integral_trapezoid_error']>=2e-4:raise ArithmeticError((name,ck))
            put(p,g=g,meta=json.dumps(ck))
        ch.unlink(missing_ok=True);twin[r,adv,eta]=np.load(p)['g']
    for (r,adv,eta),g in twin.items():
        if eta!=1.:continue
        lower=g;upper=twin[r,adv,-1.];mirror=twin[-r,adv,-1.];ref=twin[0,adv,1.];base=max(ref)
        mirror_err=max(abs(lower-mirror))/base
        direct=twin.get((r,adv,.35));mixerr=max(abs(.675*lower+.325*upper-direct))/base if direct is not None else None
        for fraction in (-1.,0.,1.):
            signal=.5*((1+fraction)*lower+(1-fraction)*upper)
            ed,_=limits(signal,4.,grid[-1]);idx=round(.65/grid[-1])
            diagnostics.append(dict(R=r,scheme=adv,eta=fraction,peak_ratio=max(signal)/base,D2_over_fixed=ed[1,1]/(1.87*base),
              E_at_065=(.5*(lower[idx]+upper[idx])-ref[idx])/base,O_at_065=.5*(lower[idx]-upper[idx])/base,
              mirror_relative=mirror_err,mix_relative=mixerr))
    save_csv(out/'wall_parity.csv',diagnostics)
    # Exponents are evaluated at one common time, before any peak is taken.
    magnitudes={(z['scheme'],z['R']):z for z in diagnostics if z['eta']==1 and z['R']>0}
    order_cols=['scheme','R_lo','R_hi','t_over_t0','even_order','odd_order']
    import csv
    with (out/'weak_rotation_orders.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=order_cols);writer.writeheader()
        for (scheme,r),lo in sorted(magnitudes.items()):
            hi=magnitudes.get((scheme,2*r))
            if hi is None or 2*r>.25:continue
            coefficients={}
            for kind,col in [('even','E_at_065'),('odd','O_at_065')]:
                coefficients[kind+'_order']=np.log2(abs(hi[col]/lo[col])) if hi[col] and lo[col] else None
            writer.writerow(dict(scheme=scheme,R_lo=r,R_hi=2*r,t_over_t0=.65,**coefficients))
    meta.update(twin_thermal_cases=len(twin_jobs),total_thermal_cases=len(conditions)+len(twin_jobs))
    centered_single=[]
    central_cases=[0,1.5,-1.5,2,-2,2.5,-2.5,4,-4] if mode=='FULL' else [0]
    for r in tqdm(central_cases,desc="One wall, centered",unit="field"):
        name=f'single_center_R{r:g}';p=out/(name+'.npz');ch=out/(name+'.checkpoint.npz')
        if not p.exists():
            u=np.load(out/(key(27,h,x,r)+'.npz'))['u']
            g,ck=explicit(u,grid,'gpu' if engine_name=='cuda' else 'cpu',ch,centered=True)
            if ck['tail']>=1e-5 or ck['energy_integral_trapezoid_error']>=2e-4:raise ArithmeticError((name,ck))
            put(p,g=g,meta=json.dumps(ck))
        ch.unlink(missing_ok=True)
        data=np.load(p);g=data['g'];ref=max(np.load(out/'single_center_R0.npz')['g'])
        ed,_=limits(g,4,grid[-1]);cut=1.87*ref
        centered_single.append(dict(R=r,threshold=cut,cpu_spec=CPU_FIXED_SPEC,D2_over_cpu_spec=ed[1,1]/CPU_FIXED_SPEC,peak=max(g),D2_over_spec=ed[1,1]/cut,D3_witness=ed[1,2],
                  D_order=1 if ed[1,0]>cut else 2 if ed[1,1]>cut else 3 if ed[1,2]>cut else 'unresolved'))
    save_csv(out/'one_wall_centered.csv',centered_single)
    meta['total_thermal_cases']+=len(central_cases)
    meta['cpu_absolute_spec']=CPU_FIXED_SPEC
    save_csv(out/'thresholds.csv',rows); (out/'run.json').write_text(json.dumps(meta,indent=2))
    files=sorted(out.glob('*.npz'))+[out/'run.json',out/'thresholds.csv',out/'wall_parity.csv',out/'one_wall_centered.csv',out/'weak_rotation_orders.csv']+src
    target=out/('PRFluids_A100_'+('PRODUCTION' if mode=='FULL' else mode)+'_results.zip');archive(target,files);return target
