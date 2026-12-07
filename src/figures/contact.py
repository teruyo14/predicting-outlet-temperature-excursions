from paths import ROOT, save, BLUE, TEAL, VERMILION
"""Plot measured time series and paired model errors from the scored panels."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=ROOT/"revision70/experiment/results"
def floats(path):
    with path.open() as f:return [{k:float(v) if v else np.nan for k,v in row.items()} for row in csv.DictReader(f)]
def plot():
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,"xtick.major.width":.65,"ytick.major.width":.65})
    fig,axes=plt.subplots(2,2,figsize=(7.,4.95),layout="constrained")
    blue,orange,green=BLUE,VERMILION,TEAL
    ax=axes[0,0]
    for rc,color,marker in zip([0,.1,.5],[blue,green,orange],["o","s","^"]):
        name=f"A1.75_Re15_R+4_rc{rc:g}"
        with np.load(OUT/"direct"/(name+"_medium_full.npz")) as d:
            t=d["t"];y=d["y"];ax.plot(t,y,color=color,marker=marker, markevery=[], label=f"{rc:g}")
            i=np.argmax(y);ax.plot(t[i],y[i],marker,color=color,ms=3)
        with np.load(OUT/"predicted"/(name+".npz")) as d:ax.plot(d["t"][::24],d["rank48"][::24,0],marker,markerfacecolor="white",mec=color,ms=2.4,mew=.7)
    ax.set(xlim=(0,3),xlabel="Time in reference transit units",ylabel="Full-ramp outlet response")
    ax.legend(title="Resistance",loc="upper right",frameon=False,fontsize=7,title_fontsize=7)
    ax=axes[0,1];rows=floats(OUT/"scores.csv")
    for s in rows:
        if s["rc"]:continue
        family=[v for v in rows if all(s[k]==v[k] for k in ("A","Re","R"))]
        col=blue if s["R"]<0 else orange
        ax.plot([v["lag_medium"] for v in family],[v["P_medium"] for v in family],color=col,alpha=.65,lw=.9)
        for v,shape in zip(family,["o","s","^"]):
            ax.plot(v["lag_medium"],v["P_medium"],shape,ms=4,mec=col,mfc="white",mew=.9)
    ax.set(xlabel="Opposed-ramp extremum spacing",ylabel="Maximum reversal excursion")
    ax.legend(handles=[Line2D([],[],marker=m,mec="0.3",mfc="white",ls="",label=l) for m,l in zip(["o","s","^"],["0","0.1","0.5"])],title="Resistance",frameon=False,ncols=3,columnspacing=.6,handletextpad=.1,loc="upper right",fontsize=7,title_fontsize=7)
    ax=axes[1,0];base=OUT/"challenge/capacity1.2";prefix="A3.25_Re15_R+4_rc0.25"
    with np.load(base/"direct"/(prefix+"_fine_split.npz")) as d:ax.plot(d["t"],d["y"],color="black",lw=2.2,label="3-D fine grid")
    with np.load(base/"predicted"/(prefix+".npz")) as d:
        for k,ls,col,desc in [("coupled","--",orange,"Coupled"),("lowpass","-.",green,"First order"),("perfect",":",blue,"Perfect contact")]:
            ax.plot(d["t"],d[k][:,1],ls=ls,color=col,lw=1.25,label=desc)
    ax.set(xlim=(0,3.7),xlabel="Time in reference transit units",ylabel="Opposed-ramp outlet response")
    ax.legend(frameon=False,fontsize=7,loc="lower right")
    ax=axes[1,1];test=[v for v in floats(OUT/"challenge/scores.csv") if v["rc"]]
    for v in test:
        e=[abs(v["lag_"+k]-v["lag_medium"]) for k in ("perfect","lowpass","coupled")]
        ax.plot(range(3),e,color=blue if v["R"]<0 else orange,marker="o" if v["R"]<0 else "^",ms=3.3,lw=1.1,alpha=.8)
    ax.set_yscale("log");ax.set_xticks(range(3),["Perfect\ncontact","First\norder","Coupled"]);ax.set(xlim=(-.2,2.2),ylabel="Absolute spacing error (transit units)")
    for ax,title in zip(axes.flat,["(a)  One velocity field, three interfaces","(b)  Paired changes in reversal timing","(c)  Additional wall and interface","(d)  Eight finite-resistance cases"]):
        ax.set_title(title,loc="left",weight="bold",fontsize=8.6);ax.grid(axis="y",alpha=.18,lw=.5)
    save(fig,'Figure_6.pdf', pad_inches=0.13)

plot()
