"""Compare prescribed wall and two-capacity exchange times on the same eight histories."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reproduction.records import INDEX, stage

def evaluate(output):
    data = ROOT / "data/stationary-contact/results/challenge"
    with TemporaryDirectory() as temp:
        work = Path(temp)
        files=json.loads(INDEX.read_text())
        stage(work,[f for f in files if f.startswith("revision70/experiment/code/") or f=="revision70/experiment/challenge/run.py"])
        sys.path.insert(0,str(work/"revision70/experiment/challenge"))
        from run import filtered, extrema, LENGTH, PR, DEPTH
        with (data/"scores.csv").open() as f:
            cases=[r for r in csv.DictReader(f) if float(r["rc"])>0]
        assert len(cases)==8
        rows=[]
        for r in cases:
            w,re,rotation,c,rc=map(float,[r[k] for k in ("A","Re","R","capacity","rc")])
            name=f"A{w:g}_Re{re:g}_R{rotation:+g}_rc{rc:g}"
            with np.load(data/f"capacity{c:g}"/"predicted"/(name+".npz")) as z:
                t=z["t"]; base=z["perfect"]; tau=rc*c*DEPTH/(LENGTH/(re*PR))
                fixed=filtered(t,base,tau)
                np.testing.assert_allclose(z["lowpass"],fixed,atol=3e-13,rtol=0)
                for tag,y in [("perfect",base),("wall",fixed),("two-capacity",filtered(t,base,tau/(1+c*DEPTH))),("modal",z["coupled"])]:
                    split=extrema(t,y[:,1]); full=extrema(t,y[:,0])
                    for grid in ["medium","fine"]:
                        amp=float(r["P_"+grid]);spacing=float(r["lag_"+grid]);peak_time=float(r["tp_"+grid])
                        rows.append(dict(width=w,rotation=rotation,capacity=c,resistance=rc,model=tag,grid=grid,
                                         amplitude=split["ceiling"],spacing=split["lag"],time_to_peak=full["tp"],
                                         amplitude_error_percent=100*abs(split["ceiling"]/amp-1),
                                         spacing_error=abs(split["lag"]-spacing),peak_time_error=abs(full["tp"]-peak_time)))
    output.mkdir(parents=True,exist_ok=True)
    with (output/"filters.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for grid in ("medium","fine"):
        for model in ("perfect","wall","two-capacity","modal"):
            group=[r for r in rows if r["model"]==model and r["grid"]==grid]
            print(grid,model,*[np.mean([r[k] for r in group]) for k in ("amplitude_error_percent","spacing_error","peak_time_error")])

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--output",type=Path,required=True)
    evaluate(cli.parse_args().output)
