"""Generate the paper figures from archived results. Usage: python transport41/figures.py"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import ScalarFormatter

D = Path(__file__).resolve().parent
R = D / "results"
OUT = D / "release" / "Historical_1-13_Figures.pdf"
OUT.parent.mkdir(exist_ok=True)
from paper_style import style, panel as panel_label, save, BLUE, RED, GRAY, INK
style()
navy,teal,red,gray=INK,BLUE,RED,GRAY
def read(name, **conds):
    with (R / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in conds.items())]
def vals(rows, key):
    return np.array([float(r[key]) for r in rows])
def page(k, title, sub):
    fig,a=plt.subplots(2,2,figsize=(8.35,6.35))
    fig.subplots_adjust(left=.105,right=.974,top=.945,bottom=.225,wspace=.39,hspace=.65)
    return fig,a.ravel()
def panel(ax,name,x,y):
    key,title=name.split('   ',1);panel_label(ax,key,title)
    ax.set(xlabel=x,ylabel=y)
def legend(ax):
    ax.legend(frameon=False, handlelength=2.3, loc="best")
labels = ["C", "D"]
colors = [red, teal]
coefs = np.array([[2,-6,5,-4,4],[-2,5,-4,6,-4]])/6
with PdfPages(OUT, metadata={"Title":"Thermal excursions in advective heat transport", "Author":"TherMoFA study"}) as pdf:
    fig, ax = page(1, "Equal spectra, different temperature excursions",
                   "Plug flow  /  same forcing, total heat, heater RMS and heating-intensity distribution  /  residence time = 1")
    t = np.arange(2001)/2000
    j = np.minimum((t*5).astype(int),4)
    for c, label, color in zip(coefs,labels,colors):
        ax[0].plot(t,c[j]*(1-abs(2*(t*5-j)-1)),label=label,color=color,lw=2)
    ax[0].axhline(0,color=gray,lw=.6)
    panel(ax[0],"a   Response to one heating step","Time since step / residence time","Outlet response, g");legend(ax[0])
    freq = np.linspace(0,18,1201); center=(np.arange(5)+.5)/5
    # Each tent has half-width 0.1, transform proportional to sinc(0.1 frequency)^2.
    spectra = [abs((2*np.pi*freq)*np.sinc(.1*freq)**2*(np.exp(-2j*np.pi*freq[:,None]*center)@c))**2 for c in coefs]
    ax[1].plot(freq,spectra[0]/max(spectra[0]),color=red,lw=2,label="C")
    ax[1].plot(freq[::34],spectra[1][::34]/max(spectra[0]),"o",ms=3.7,mfc="white",mec=teal,label="D")
    panel(ax[1],"b   Transfer powers coincide","Frequency × residence time","Normalized transfer power");legend(ax[1])
    rows=read("envelope")
    vx=vals(rows,"v"); hi=vals(rows,"C2"); lo=vals(rows,"D2")
    ax[2].fill_between(vx,lo,hi,color="#DDF3DE",label="C: 2 jumps, D: 3")
    ax[2].plot(vx,hi,color=red,lw=1.5,label="C, two-jump limit")
    ax[2].plot(vx,lo,color=teal,lw=1.3,ls="--",label="D, two-jump limit")
    ax[2].plot(1.1,1.87,"o",color=navy,ms=4)
    ax[2].annotate("test point",(1.1,1.87),(.4,2.5),fontsize=8,arrowprops={"arrowstyle":"-","color":gray})
    panel(ax[2],"c   Where the required counts differ","Jump angle (rad)","Temperature threshold");legend(ax[2])
    for i,(label,color) in enumerate(zip(labels,colors)):
        rows=read("onset",code=label);tau=vals(rows,"tau")
        ax[3].loglog(tau,vals(rows,"prob"),"o-",ms=4,color=color,label=f"{label}  (m = {i+2})")
        lead=[6.0015302751e-6,7.49070e-4][i]
        ax[3].loglog(tau,lead*tau**(-i-2),"--",color=color,lw=1)
    panel(ax[3],"d   Probability at a stationary time",r"Correlation time $\tau$ / residence time",r"$P(|Y|>1.87)$");legend(ax[3])
    save(fig,pdf,pdf.get_pagecount()+1)

    fig,ax=page(2,"Source statistics and a pulse test on a measured sensor",
                "A/B vary the stochastic source in one simulated channel. C/D are delayed commands applied to one measured calibration pulse.")
    for law,lab,col,m in [("angle","A",red,"o"),("mixed","B",teal,"s")]:
        rows=read("laws",gamma="0.3",cap="0.2",law=law,heat="balanced")
        tx=vals(rows,"tau")
        ax[0].loglog(tx,vals(rows,"K6"),marker=m,ms=3,lw=1.7,color=col,label=f"{lab}, sixth")
        if law=="angle":ax[0].loglog(tx,vals(rows,"K4"),"--",color=navy,label="A = B, fourth")
        rows=read("risk",law=law,relative="1.5")
        ax[1].loglog(vals(rows,"tau"),vals(rows,"prob"),marker=m,lw=1.7,ms=4,color=col,label=f"{lab}, physical")
    rows=read("sensor_noise",sd_over_peak="0.2")
    ax[1].loglog(vals(rows,"tau"),vals(rows,"prob"),"^--",ms=4,color=gray,label="A, with sensor noise")
    panel(ax[0],"a   Same fourth moment at every time scale",r"$\tau$ / residence time","Standardized moment");legend(ax[0])
    panel(ax[1],"b   Fixed threshold in the same channel",r"$\tau$ / residence time",r"$P(|Y|>1.5\,g_{\max})$");legend(ax[1])
    for k,flow,col in [(11,"30",navy),(13,"2",teal)]:
        rows=read("pulse_curve",fig=k);ax[2].plot(vals(rows,"time_s"),vals(rows,"pulse_ohm"),color=col,lw=2,label=f"{flow} µL/min")
        for label,color in zip(labels,colors):
            rows=read("echo",fig=k,baseline="ramp",px=0,stop="8.0",code=label)
            ax[3].plot(vals(rows,"delay_s"),vals(rows,"normalized_peak"),marker="o" if k==11 else "s",ms=4,
                ls="-" if k==11 else "--",color=color,label=f"{label}, {flow} µL/min")
    panel(ax[2],"c   Published single-pulse response","Time on original trace (s)","Change in resistance (Ω)");legend(ax[2])
    ax[3].axhline(1.87,ls=":",color=navy,lw=1);ax[3].text(1.02,1.89,"1.87",size=8)
    ax[3].set(xticks=[1,2,4,8],ylim=(1.08,2.02))
    panel(ax[3],"d   Predicted response to one out-and-back input","Spacing of commanded pulses (s)","Peak / calibration peak");legend(ax[3])
    save(fig,pdf,pdf.get_pagecount()+1)

    fig,ax=page(3,"From ideal advection to a wall and a hydraulic manifold",
                "The duct comparison fixes the heater RMS and absolute threshold. The four-branch tests compare matched nominal flow and matched pump power.")
    data=np.load(R/"lobe_shapes.npz");x=(np.arange(32)+.5)/32;f=2*x-1
    for name,lab,shape,color in [("tilt","Linear gradient",f,red),("balanced_lobes","Corrected cosine",np.cos(2*np.pi*x)-.2456488007*f,teal)]:
        g=data["duct_"+name]/np.sqrt(np.mean(shape**2));ax[0].plot(np.arange(len(g)+1)*.1,np.r_[0,g],color=color,lw=2,label=lab)
        rows=read("duct_risk",heat=name,spec="fixed");ax[1].loglog(vals(rows,"tau"),vals(rows,"prob"),"o-",lw=2,ms=4,color=color,label=lab)
    ax[0].axhline(0,color=gray,lw=.6);ax[0].set_xlim(0,3.5)
    panel(ax[0],"a   Duct with conjugate heat transfer","Time since step / residence time","Outlet response at unit heater RMS");legend(ax[0])
    panel(ax[1],"b   Common absolute threshold of 0.15",r"$\tau$ / residence time",r"$P(|Y|>0.15)$");legend(ax[1])
    rows=read("code_transplant")
    ax[2].bar([0,1,2],100*vals(rows,"spectral_L2_relative"),color=["#91afba","#5d8c9a",teal],width=.55)
    for i,z in enumerate(100*vals(rows,"spectral_L2_relative")):ax[2].text(i,z+.8,f"{z:.1f}%",ha="center",size=9)
    ax[2].set(xticks=[0,1,2],xticklabels=["40 × 16","80 × 24","160 × 32"],ylim=(0,39))
    panel(ax[2],"c   Ideal spatial codes in diffusive flow","Axial × transverse fluid cells","Relative transfer-power mismatch (%)")
    group=[("16","nominal flow"),("16","pump power"),("32","pump power")]
    for i,(name,color) in enumerate([("U",red),("Z",teal)]):
        for j,(grid,match) in enumerate(group):
            r=(read("network",grid=grid,test=name+"60",metric="gap") if match=="nominal flow" else read("power",grid=grid,layout=name+"60",test="gap"))[0]
            lo,y,hi=[float(r[k]) for k in ["lo","mean","hi"]]; ax[3].errorbar(y,2-j+.11*(1-2*i),xerr=np.array([[y-lo],[hi-y]]),fmt="o",ms=4,color=color,capsize=3,label=name if j==0 else None)
    ax[3].set(yticks=[0,1,2],yticklabels=["Power, 96","Power, 512","Flow, 512"],ylim=(-.5,2.5))
    ax[3].axvline(0,color=gray,ls="--",lw=.9)
    panel(ax[3],"d   Four-branch wall-temperature contrast","Source-law difference G (K)","");legend(ax[3])
    save(fig,pdf,pdf.get_pagecount()+1)
    from paper_fields import make
    make(pdf)
    from figures_l4 import plot11,plot12,plot13
    plot11(pdf);plot12(pdf);plot13(pdf)
print(OUT)
