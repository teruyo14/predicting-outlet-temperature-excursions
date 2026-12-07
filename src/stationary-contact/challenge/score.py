from run import *
import csv
def score():
    digest,doc=verify(); rows=[]; gaps=[];methods=("coupled","lowpass","perfect")
    scores={};horizon=0.
    for row in doc["rows"]:
        c=tuple(row["case"]);cap=row["cap"];a,re,r,rc=c
        v=dict(A=a,Re=re,R=r,rc=rc,capacity=cap)
        for name,profile,metric in [("tp","full","tp"),("lag","split","lag"),("P","split","ceiling")]:
            for m in methods:v[name+"_"+m]=row["scores"][m][profile][metric]
            for g in ("coarse","medium","fine"):
                if g=="fine" and rc==0:continue
                f=DEST/stem(cap)/"direct"/(key(c)+f"_{g}_{profile}.npz")
                with np.load(f) as z:
                    assert str(z["lock"])==digest
                    y,t=z['y'],z['t'];v[name+"_"+g]=extrema(t[t<=6],y[t<=6])[metric]
                    if g=="fine":horizon=max(horizon,abs(extrema(t,y)[metric]-v[name+"_"+g]))
        rows.append(v);scores[(a,r,cap,rc)]=v
    for a,cap,rc in product([1.75,3.25],[.4,1.2],[0.,.25]):
        row=dict(A=a,capacity=cap,rc=rc)
        for m in (*methods,"medium","coarse")+(("fine",) if rc else ()):
            row[m]=scores[(a,4,cap,rc)]["tp_"+m]-scores[(a,-4,cap,rc)]["tp_"+m]
        gaps.append(row)
    for filename,tab in [("scores",rows),("rotation_gaps",gaps)]:
        with (DEST/(filename+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in tab for k in v)));w.writeheader();w.writerows(tab)
    active=[v for v in rows if v['rc']];summary=dict(lock=digest,n=len(rows),positive=len(active),max_horizon_change=horizon)
    for q in ("tp","lag","P"):
        out={}
        for g in ("medium","fine"):
            errs={m:np.array([abs(v[q+"_"+m]-v[q+"_"+g])/(v[q+"_"+g]/100 if q=="P" else 1) for v in active]) for m in methods}
            out[g]={m:float(e.mean()) for m,e in errs.items()}
            out[g]["coupled_wins_vs_lowpass"]=int((errs["coupled"]<errs["lowpass"]).sum())
            out[g]["lowpass_wins_vs_perfect"]=int((errs["lowpass"]<errs["perfect"]).sum())
        summary[q]=out
    summary["gaps"]={m:dict(mae=float(np.mean([abs(v[m]-v["medium"]) for v in gaps if v["rc"]])),correct=int(sum(np.sign(v[m])==np.sign(v["medium"]) for v in gaps if v["rc"]))) for m in methods}
    (DEST/"scores.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))
if __name__=="__main__":score()
