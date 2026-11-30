from pathlib import Path
import csv

work = Path(__file__).resolve().parent
out = work
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator

plt.rcParams.update({
    "text.usetex": True, "font.family":"serif", "font.serif":["Computer Modern Roman"],
    "text.latex.preamble":r"\usepackage{amsmath}", "font.size":8, "axes.labelsize":8,
    "axes.linewidth":.55, "legend.frameon":False, "xtick.direction":"out", "ytick.direction":"out",
    "xtick.major.size":2.2, "ytick.major.size":2.2, "xtick.major.width":.48, "ytick.major.width":.48,
    "xtick.major.pad":1.6, "ytick.major.pad":1.6, "xtick.labelsize":7,"ytick.labelsize":7,
    "axes.labelpad":1.3, "axes.unicode_minus":False, "axes.formatter.use_mathtext":True,
})
blue, orange = "#1f77b4", "#ff7f0e"
method_colors = {"ssa": "#00865e", "tau": orange}
mf = dict(color=blue, lw=1.15, zorder=5)
theory = dict(color="#303030", lw=1.05, ls=(0,(3,2)))
large = dict(color=blue, lw=1.15, ls=(0,(1,1.6)))
def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def col(rows, key):
    return np.array([float(r[key]) for r in rows])
def points(ax, rows, key, method):
    x, y, lo, hi = (col(rows,k) for k in [key,"beta","beta_ci_low","beta_ci_high"])
    assert np.isfinite([x,y,lo,hi]).all() and (lo<=hi).all()
    color = method_colors[method]
    marker,ms=("s",3.45) if method=="ssa" else ("o",2.45)
    ax.errorbar(x,(lo+hi)/2,yerr=(hi-lo)/2,fmt="none",ecolor=color,elinewidth=.57,capsize=1.15,capthick=.55,zorder=3)
    ax.plot(x,y,ls="none",marker=marker,ms=ms,mec=color,mfc="white",mew=.7,zorder=4)
def marker(method):
    return Line2D([], [], ls="", marker="s" if method=="ssa" else "o",mfc="white",mec=method_colors[method],mew=.7,ms=3.45 if method=="ssa" else 2.45)
def panel(ax, idx):
    ax.annotate("("+chr(97+idx)+")", xy=(0,1), xycoords="axes fraction",
                xytext=(-14,7), textcoords="offset points", va="bottom", ha="left", fontsize=8, clip_on=False)
def canvas(height):
    return plt.figure(figsize=(508.095/72,height/72))
def square(fig,left,bottom,side):
    width,height = fig.get_size_inches()*72
    return fig.add_axes((left/width,bottom/height,side/width,side/height))
def save(fig, stem):
    for ext in ("pdf","png"):
        fig.savefig(out/(stem+"."+ext),dpi=260,facecolor="white")
    plt.close(fig)
def legend(fig, handles, labels, ncol):
    fig.legend(handles, labels, loc="lower center",bbox_to_anchor=(.5,.003), ncol=ncol,
               handlelength=1.9,handletextpad=.5,columnspacing=1.45,borderaxespad=0,fontsize=8)

cases=[("critical_refinement","critical_pure_loss"),("critical_refinement","critical_mixed_04"),
       ("critical_refinement","critical_mixed_08"),("production","zero_loss_endpoint"),
       ("production","upper_loss_01"),("production","upper_loss_03")]
def source(run):return work/run/"window_exponents.csv"
data={run:load(source(run)) for run in set(r for r,c in cases)}
fig=canvas(301)
axes=np.array([square(fig,52+155*(k%3),173 if k<3 else 38,109) for k in range(6)])
for k,(run,case) in enumerate(cases):
    ax=axes.flat[k]; rows=[r for r in data[run] if r["case"]==case and r["window"]=="span1"]
    eps=min(float(r["epsilon"]) for r in rows if r["method"]=="tau")
    selected=sorted([r for r in rows if float(r["epsilon"])==eps and r["method"]=="tau"], key=lambda r:int(r["N_high"]))
    exact=[r for r in rows if r["method"]=="ssa"]
    assert all(int(r["N_high"])==4*int(r["N_low"]) for r in selected+exact)
    x=col(selected,"N_high")
    ax.plot(x,col(selected,"beta_meanfield"),**mf)
    ax.plot(x,col(selected,"beta_leading_log_law"),**theory)
    points(ax,exact,"N_high","ssa");points(ax,selected,"N_high","tau")
    ax.set_xscale("log");ax.xaxis.set_minor_locator(NullLocator())
    if k<3:
        ax.set(xlim=(1.65e5,2.25e7),ylim=(1.853,2.007),yticks=[1.88,1.92,1.96,2.0],xticks=[1e6,1e7])
    else:
        ax.set(xlim=(680,2.6e7),xticks=[1e3,1e5,1e7])
        if k>3: ax.set(ylim=(.972,1.30),yticks=[1.0,1.1,1.2,1.3])
        else: ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if k>=3: ax.set_xlabel(r"$N$")
    if k%3==0:ax.set_ylabel(r"$\beta$",labelpad=1.8)
    # Parameter values identify the cuts; boundary names and estimators belong in the caption.
    val=float(selected[0]["g_xi" if k<3 else "gbar_gamma"])
    ax.set_title((r"$g_\xi=" if k<3 else r"$\bar g_\gamma=")+f"{val:g}$",fontsize=8,pad=5)
    panel(ax,k)
    for r in selected+exact:
        assert ax.get_ylim()[0]<=float(r["beta_ci_low"])<=float(r["beta_ci_high"])<=ax.get_ylim()[1], (k,r,ax.get_ylim())
legend(fig,[marker("ssa"),marker("tau"),Line2D([],[],**mf),Line2D([],[],**theory)],
       ["Gillespie","Tau-leaping","Mean field","Leading law"],4)
save(fig,"critical_scaling")
