"""Score the complete locked panel. The public CSVs contain every paired contrast."""
from pathlib import Path
import sys, csv, json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from study import CASES, CONTACTS, FLOWS, OUT, ROOT, NAMES, D, key, verify, extrema, jobs

def stable(m,c):
    return bool(np.sign(m)==np.sign(c) and abs(m)>abs(m-c))
def dump(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
def mag(x):
    x=np.abs(x)
    return dict(mean=float(np.mean(x)),max=float(np.max(x)))
def limits(x):return [float(min(x)),float(max(x))]
def run():
    digest,doc=verify()
    grid={};raw={};long=[];returns=[];div=[];case_rows=[];contacts=[];gaps=[]
    metas=[json.loads(str(np.load(p)["meta"])) for p in sorted((OUT/"flows").glob("*.npz"))]
    for case,g,n,lag,lock in jobs(doc,digest):
        with np.load(OUT/"direct"/(key(case)+f"_{g}_{n}.npz")) as z:
            assert str(z['lock'])==digest
            t,y=z['t'],z['y']; assert np.all(np.isfinite(y))
            actual=float(z['lag']);div.append(float(z['div']))
        raw[case,g,n]=t,y,actual
        if n=="return":continue
        use=t<=6; s=extrema(t[use],y[use]); grid[case,g,n]=s
        if g=="fine":
            extended=extrema(t,y)
            long.append(max(abs(s[k]-extended[k]) for k in ("tp","tm","lag","ceiling")))
    data={}
    for docrow in doc["predictions"]:
        case=tuple(docrow["case"]); a,re,r,rc=case; s=docrow["scores"];b=docrow["baselines"]
        row=dict(A=a,Re=re,R=r,rc=rc)
        for name,profile,target in [("tp","full","tp"),("lag","split","lag"),("P","split","ceiling")]:
            for level in ("coarse","medium","fine"):
                ent=grid.get((case,level,profile))
                row[name+"_"+level]=float(ent[target]) if ent else np.nan
            for rank in ("24","48"):row[name+"_r"+rank]=s[rank][profile][target]
        row.update(b)
        with np.load(OUT/"predicted"/docrow["file"]) as pred:
            for j,n in enumerate(NAMES):
                t,y,_=raw[case,"medium",n]
                err=np.interp(t,pred["t"],pred['rank48'][:,j])-y
                row[n+"_max_trace_error_over_range"]=float(np.max(abs(err))/np.ptp(y))
        case_rows.append(row); data[case]=row
        if rc==.5:
            t,y,actual=raw[case,"medium","return"]
            _,step,_=raw[case,"medium","split"]
            delayed=np.interp(t-actual,t,step,left=0)
            measured=D*max(abs(y)); ceiling=row["P_medium"]
            returns.append(dict(A=a,Re=re,R=r,rc=rc,locked_lag=row["lag_r48"],applied_lag=actual,actual_amplitude=measured,step_ceiling=ceiling,
                 attained=measured/ceiling,superposition_linf=float(D*max(abs(y-step+delayed))),peak_at=float(t[np.argmax(abs(y))])))
    for flow in FLOWS:
        for rc in CONTACTS[1:]:
            v,z=data[(*flow,rc)],data[(*flow,0.)]
            row=dict(A=flow[0],Re=flow[1],R=flow[2],rc=rc)
            for q in ("tp","lag","P"):
                for lvl in ("coarse","medium","fine","r24","r48"):
                    row[q+"_"+lvl]=v[q+"_"+lvl]-z[q+"_"+lvl]
                row[q+"_mesh_stable"]=stable(row[q+"_medium"],row[q+"_coarse"])
            row["P_fraction_loss"]=-row["P_medium"]/z["P_medium"]
            contacts.append(row)
    for a in (1.75,3.25):
        for re in (9,15):
            for rc in CONTACTS:
                row=dict(A=a,Re=re,rc=rc)
                for lvl in ("coarse","medium","fine","r24","r48"):
                    row[lvl]=data[a,re,4,rc]["tp_"+lvl]-data[a,re,-4,rc]["tp_"+lvl]
                row["perfect"]=data[a,re,4,0.]["tp_r48"]-data[a,re,-4,0.]["tp_r48"]
                row["mesh_stable"]=stable(row["medium"],row["coarse"])
                gaps.append(row)
    dump("scores",case_rows);dump("paired_contact",contacts);dump("rotation_gaps",gaps);dump("applied_returns",returns)
    finite=[v for v in case_rows if v["rc"]]; big=[v for v in contacts if v["rc"]==.5]
    fine=[v for v in case_rows if np.isfinite(v["tp_fine"])]
    summary=dict(lock=digest,flows=len(metas),n_cases=len(case_rows),histories=len(raw),return_count=len(returns),fine_cases=len(fine),
                 max_flow_residual=max(m["residual"] for m in metas),max_transport_divergence=max(div),max_fine_horizon_change=max(long))
    for name,rows in [("all",case_rows),("finite",finite)]:
        out={}
        for q,base in [("tp","perfect_tp"),("lag","common_lag"),("P","common_ceiling")]:
            for method,k in [("aware",q+"_r48"),("low",q+"_r24"),("perfect",base)]+([("delay","lumped_tp")] if q=="tp" else []):
                out[q+"_"+method]=mag([v[k]-v[q+"_medium"] for v in rows])
                if q=="P":out["mape_"+method]=100*np.mean([abs(v[k]/v["P_medium"]-1) for v in rows])
        summary[name]=out
    summary["gaps"]=dict(ages=limits([v['medium'] for v in gaps]),aware=mag([v["r48"]-v["medium"] for v in gaps]),correct=sum(np.sign(v['r48'])==np.sign(v['medium']) for v in gaps).item(),
        stable=sum(v["mesh_stable"] for v in gaps),finite_perfect=mag([v["perfect"]-v["medium"] for v in gaps if v["rc"]]),finite_aware=mag([v["r48"]-v["medium"] for v in gaps if v["rc"]]))
    summary["effects"]={q:dict(span=limits([v[q+"_medium"] for v in big]),max_fine_medium=max(abs(v[q+"_fine"]-v[q+"_medium"]) for v in big if np.isfinite(v[q+"_fine"])),
        aware_delta=mag([v[q+"_r48"]-v[q+"_medium"] for v in contacts]),stable=sum(v[q+"_mesh_stable"] for v in contacts)) for q in ("tp","lag","P")}
    summary["loss_fraction_range"]=limits([v["P_fraction_loss"] for v in big])
    summary["grid"]={q:dict(all_cm=mag([v[q+"_medium"]-v[q+"_coarse"] for v in case_rows]),sentinel_mf=mag([v[q+"_medium"]-v[q+"_fine"] for v in fine]),sentinel_fine_err=mag([v[q+"_r48"]-v[q+"_fine"] for v in fine])) for q in ("tp","lag","P")}
    summary["attained"]=limits([v["attained"] for v in returns]); summary["max_return_identity_error"]=max(v["superposition_linf"] for v in returns)
    summary["limiting_pair"]={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in max(big,key=lambda v:v["tp_medium"]).items()}
    summary["trace_max"]=max(max(v[n+"_max_trace_error_over_range"] for n in NAMES) for v in case_rows)
    summary["interior"]=all(0<s["tp"]<6 and 0<s["tm"]<6 for (c,g,n),s in grid.items() if n=="split")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item())+"\n")
    print(f"{len(raw)} direct integrations; {len(case_rows)} paired operating points; {len(gaps)} rotation contrasts; lock {digest}")
if __name__=="__main__":run()
