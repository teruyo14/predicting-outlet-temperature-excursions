"""Reproduce post hoc periodic grid checks and a reference-free rank-disagreement screen."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from reproduction.records import INDEX, stage

# Closest matched 32-cell pulses below/above 0.23, the amplification example,
# and the four traces in the fixed-interval interaction closest to |I48| = 0.01.
GRID_CASES = [
    ("below", "A2_P2_Re9_E45_H35_R-4", 7, .625),
    ("above", "A2_P2_Re9_E45_H35_R+4", 5, .625),
    ("amplification", "A2_P1_pulse_R+4_C040_RC000", 14, 1.25),
    ("amplification", "A2_P1_pulse_R+4_C040_RC025", 14, 1.25),
    ("interaction", "A2_P2_pulse_R+4_C040_RC000", 6, .75),
    ("interaction", "A2_P2_pulse_R+4_C040_RC025", 6, .75),
    ("interaction", "A2_P1_steady_R+4_C040_RC000", 0, .75),
    ("interaction", "A2_P1_steady_R+4_C040_RC025", 0, .75),
]
LAGS = [.25, .375, .5, .625, .75, .875, 1., 1.25, 1.5]

def save_table(path, rows):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def grid_check(index, work, out, fine=False):
    purpose, key, phase, lag = GRID_CASES[index]
    harmonic = purpose in ("below", "above")
    code = work / ("revision74" if harmonic else "revision80") / "bundle/code"
    sys.path.insert(0, str(code))
    from design import BY_ID
    if harmonic:
        from context74 import configure
    else:
        from design import configure
    flow = configure(BY_ID[key], work / ("cache-" + key))
    from reference import GRIDS, coefficients, cpu_trace
    GRIDS["check24"] = (24, 120, 6, 24, 96, 64, 256)
    GRIDS["check64"] = (64, 320, 16, 64, 256, 512, 1024)
    hnew = 64 if fine else 24
    grid = f"check{hnew}"
    low = cpu_trace(flow, grid, coefficients(flow, grid), phase, lag)
    traces = {hnew: low}
    for h in (32, 48):
        name = f"raw/gpu{h}/{key}/phase{phase:02d}.npz"
        if harmonic:
            with ZipFile(DATA / "pressure-harmonics/analysis/direct-responses.zip") as z:
                body = z.read(name)
        else:
            entry = DATA / "pulsating-contact/analysis/direct-responses" / name
            if not entry.exists():
                assert h == 48 and purpose == "amplification"
                with np.load(DATA / "pulsating-contact/analysis/posthoc_fine.npz") as z:
                    traces[h] = z["rc025" if key.endswith("025") else "rc0"]
                continue
            body = entry.read_bytes()
        with np.load(io.BytesIO(body)) as z:
            traces[h] = z["y"][1 + LAGS.index(lag)]
    rows = []
    for h,y in traces.items():
        assert y.shape == low.shape and np.isfinite(y).all()
        rows.append(dict(purpose=purpose,case=key,phase=phase,interval=lag,
                         grid=h,positive=y.max(),negative=y.min(),peak=abs(y).max(),
                         peak_time=abs(y).argmax()/64))
    study = "grid64" if fine else "grid"
    np.savez_compressed(out/f"{study}-{index}.npz", t=np.arange(len(low))/64, **{f"h{hnew}":low})
    save_table(work/f"{study}-{index}.csv", rows if not fine else rows[:1])

def rank_check(key, work, out):
    code = work / "revision74/bundle/code"
    sys.path.insert(0,str(code))
    from design import BY_ID
    from context74 import configure
    flow = configure(BY_ID[key],work / ("rank-" + key))
    import predict
    from unittest.mock import patch
    import importlib.util
    spec=importlib.util.spec_from_file_location("rank_integration",work/"revision89/periodic.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    orbit=next((DATA/"pressure-harmonics/production/cache"/key/"orbits").glob("*_h16_n64.npz"))
    with patch.object(predict,"path",return_value=orbit):
        steps64=module.integrate(flow,predict.modes(flow,64))
    with np.load(DATA/"pressure-harmonics/inputs/forecasts"/(key+".npz")) as z:
        steps32=z["phase"]
    waves32=predict.pulses(steps32,flow[1],"phase")
    waves64=predict.pulses(steps64,flow[1],"phase")
    rows=[]
    with ZipFile(DATA/"pressure-harmonics/analysis/direct-responses.zip") as z:
        for phase in range(16):
            with np.load(io.BytesIO(z.read(f"raw/gpu48/{key}/phase{phase:02d}.npz"))) as ar:
                direct=ar["y"][1:]
            for j,lag in enumerate(LAGS):
                a,b,y=waves32[phase,j],waves64[phase,j],direct[j]
                gap=abs(a.max()+a.min())
                delta=abs(a-b).max()
                def dominant(x):
                    times=np.flatnonzero(abs(x)>=abs(x).max()-1e-12)
                    return int(times[0])
                i,k=dominant(a),dominant(y)
                rows.append(dict(case=key,phase=phase,interval=lag,rank32_gap=gap,
                    rank_disagreement=delta,flag=int(gap<=2*delta),
                    direct_sign_change=int(np.sign(a[i])!=np.sign(y[k])),
                    timing_error=abs(i-k)/64))
    save_table(work/("rank-"+key+".csv"),rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=["grid","grid64","rank"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--job");parser.add_argument("--work",type=Path)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.job is not None:
        if args.study.startswith("grid"): grid_check(int(args.job),args.work,out,args.study=="grid64")
        else: rank_check(args.job,args.work,out)
        print(args.study,args.job,"complete",flush=True);return
    from concurrent.futures import ThreadPoolExecutor
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        files=json.loads(INDEX.read_text())
        stage(work,[p for p in files if p.startswith(("revision74/bundle/code/","revision80/bundle/code/")) or p=="revision89/periodic.py"])
        if args.study.startswith("grid"):
            jobs=list(map(str,range(len(GRID_CASES))))
        else:
            with (DATA/"refinement-and-control/periodic.csv").open() as f:
                jobs=sorted({r["case"] for r in csv.DictReader(f)})
            assert len(jobs)==8
        def run(job):
            subprocess.run([sys.executable,__file__,args.study,"--job",job,"--work",tmp,"--output",str(out)],check=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(run,jobs))
        rows=[]
        for job in jobs:
            with (work/f"{args.study}-{job}.csv").open() as f: rows.extend(csv.DictReader(f))
        save_table(out/(args.study+".csv"),rows)

if __name__=="__main__":
    main()
