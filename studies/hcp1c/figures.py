"""Vector and PNG exports from portable reductions only."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

from model import rotation

INK, CYAN, RUST, GOLD, GRAY = "#142f46", "#00786f", "#b34031", "#cf8728", "#50697a"
LIGHT = "#dce6e9"
SETTINGS = [(298, 1.), (298, .2), (773, 1.), (773, .2)]
LABELS = ["298 K  /  cube", "298 K  /  flat", "773 K  /  cube", "773 K  /  flat"]
WIDTH = 7.25
plt.rcParams.update({"font.size":9.6, "font.family":"DejaVu Sans", "axes.titlesize":10,
                     "axes.titleweight":"bold", "axes.titlepad":8, "text.color":INK,
                     "axes.labelcolor":INK, "xtick.color":GRAY, "ytick.color":GRAY,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":LIGHT, "xtick.major.size":0, "ytick.major.size":0,
                     "pdf.fonttype":42, "legend.frameon":False, "axes.axisbelow":True,
                     "axes.formatter.useoffset":False})


def export(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/(name+".pdf"), metadata={"CreationDate":None, "ModDate":None})
    fig.savefig(folder/(name+".png"), dpi=220)
    plt.close(fig)


def geometry(data, folder):
    fig = plt.figure(figsize=(WIDTH, 3.05))
    a = pd.read_csv(data/"orientations.csv")
    align = [abs(rotation(q)[2, 2]) for q in a.values[:, 1:]]
    cm = plt.get_cmap("viridis")
    proj = np.array([[.866, .5, 0], [-.30, .52, .8]])
    for r, cx, label in [(1., .208, "Cube   ·   r = 1"), (.2, .675, "Flat   ·   r = 0.2")]:
        edge = np.array([1., 1., r])*r**(-1/3)/4
        ax = fig.add_axes([cx-.204 if r == 1 else cx-.325, .20, .409 if r == 1 else .65, .685])
        for side, fixed in [(0,3), (1,0), (2,3)]:
            for i in range(4):
                for j in range(4):
                    vertex = np.insert([i, j], side, fixed)
                    color = cm(align[vertex@[1,4,16]])
                    square = np.array([[0,0],[1,0],[1,1],[0,1]])
                    offsets = np.insert(square, side, int(fixed>0), axis=1)
                    xy = ((vertex+offsets-2)*edge) @ proj.T
                    ax.add_patch(Polygon(xy, fc=color, ec="white", lw=.55))
        ax.set(xlim=(-.79,.79) if r == 1 else (-1.255,1.255), ylim=(-.81,.81))
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(cx, .935, label, ha="center", weight="bold")
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(Normalize(0, 1), cm),
                       cax=fig.add_axes([.37,.109,.48,.04]), orientation="horizontal")
    bar.set_ticks([0,.25,.5,.75,1])
    bar.outline.set_visible(False)
    fig.text(.295,.107,r"$|\mathbf{c}\cdot\mathbf{e}_3|$", fontsize=12, ha="right")
    export(fig, folder, "geometry")


def sections(data, folder):
    df = pd.read_csv(data/"sections.csv.gz")
    df = df[df.m == 4]
    fig = plt.figure(figsize=(WIDTH, 5.4))
    limit = np.ceil(abs(df.s33-100).max()/5)*5
    norm = Normalize(100-limit, 100+limit)
    cm = LinearSegmentedColormap.from_list("axial", ["#174577","#56aaca","#f7f4e8","#ee9753","#9c2120"])
    for K, x in [(298, .097), (773, .59)]:
        fig.text(x+.16,.955,f"{K} K",ha="center",weight="bold",fontsize=11)
        for r, y, h in [(1., .45, .438), (.2, .23, .0876)]:
            a = df[(df.K == K) & (df.r == r)]
            z = a.pivot(index="z", columns="x", values="s33").values
            assert z.shape == (32,32)
            ax = fig.add_axes([x, y, .32, h])
            ax.pcolormesh(np.linspace(0,1,33), np.linspace(0,1,33), z, cmap=cm, norm=norm,
                          shading="flat", edgecolors="face", linewidth=.05)
            for i in (.25, .5, .75):
                ax.axhline(i, lw=.6, color=INK, alpha=.48)
                ax.axvline(i, lw=.6, color=INK, alpha=.48)
            ax.set(xticks=[0,.5,1], yticks=[0,.5,1] if r == 1 else [0,1])
            if K == 298:
                ax.set_ylabel("z / L₃")
            ax.set_title(f"r = {r:g}",loc="left", fontsize=9)
            if r == .2:
                ax.set_xlabel("x / L₁")
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cm),
                       cax=fig.add_axes([.32,.072,.50,.026]), orientation="horizontal")
    bar.outline.set_visible(False)
    fig.text(.272,.073,"σ₃₃  (MPa)", ha="right",weight="bold")
    export(fig, folder, "sections")


def rows(df, K, r, method, load="E33", m=4, family="ti"):
    return df[(df.K == K) & (df.r == r) & (df.method == method) & (df.family == family)
              & (df.load == load) & (df.m == (0 if method == "HCP" else m))].sort_values("perm")


def arrangements(df, folder):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.7))
    fig.subplots_adjust(left=.092,right=.97,top=.89,bottom=.13,wspace=.29,hspace=.53)
    for i,K in enumerate((298,773)):
        for ax, key, unit in zip(axes[i], ("C33_GPa", "sd"), ("C₃₃  (GPa)", "SD of σ₃₃  (MPa)")):
            ax.grid(axis="y", color=LIGHT)
            ax.set_title(f"{K} K     {unit}", loc="left")
            for x,r in enumerate((1., .2)):
                a = rows(df,K,r,"FE")[key].to_numpy()
                pred = rows(df,K,r,"HCP")[key].iloc[0]
                if x == 0:
                    other = rows(df,K,.2,"FE")[key].to_numpy()
                    assert len(a) == len(other) == 100
                    ax.plot([0,1], [a,other],color="#b3c5cc",lw=.45,alpha=.43)
                ax.scatter(np.full(len(a),x),a,s=10,color=CYAN,alpha=.53,edgecolor="none")
                ax.plot([x-.18,x+.18], [a.mean()]*2, color=INK, lw=2.3)
                ax.scatter(x,pred,color=RUST,s=41,zorder=4,marker="D",ec="white",lw=.6)
            ax.set(xlim=(-.36,1.36), xticks=[0,1], xticklabels=["Cube","Flat"])
            ax.margins(y=.14)
    keys = [Line2D([],[],marker="o",ls="",color=CYAN), Line2D([],[],c=INK,lw=2),
            Line2D([],[],marker="D",ls="",color=RUST)]
    fig.legend(keys, ["FE assignment", "FE mean", "HCP1A"], ncol=3, loc="lower center",fontsize=9)
    export(fig, folder, "arrangements")


def refinement(df, folder):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.55))
    fig.subplots_adjust(left=.106,right=.97,top=.895,bottom=.15,wspace=.32,hspace=.52)
    for i,K in enumerate((298,773)):
        for ax,key,unit in zip(axes[i], ("C33_GPa", "sd"), ("C₃₃  (GPa)", "SD of σ₃₃  (MPa)")):
            ax.set_title(f"{K} K     {unit}", loc="left")
            ax.grid(axis="y", color=LIGHT)
            for r,col in [(1.,INK),(.2,CYAN)]:
                y = [rows(df,K,r,"FE",m=m).iloc[0][key] for m in (2,4,8)]
                ax.plot([0,1,2], y, "o-", ms=5, c=col, lw=1.6)
            ax.set(xticks=[0,1,2], xticklabels=["m = 2","4","8"], xlim=(-.15,2.15))
            ax.margins(y=.18)
    fig.legend(axes[0,0].lines, ["Cube", "Flat"], loc="lower center", ncol=2)
    export(fig, folder, "refinement")


def conditions(neigh, folder):
    a = neigh[(neigh.family == "ti") & (neigh.region == "all") & (neigh.K == 773)]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharey="row", sharex=True)
    fig.subplots_adjust(left=.105,right=.967,top=.91,bottom=.20,wspace=.12,hspace=.17)
    for j, r in enumerate((1.,.2)):
        b = a[a.r == r].sort_values("alignment")
        axes[0,j].set_title(f"773 K   /   r = {r:g}",loc="left")
        for ax,fe,hcp in [(axes[0,j], b.s33,b.hcp_mean),
                          (axes[1,j],np.sqrt(b.cov_33_33),np.sqrt(b.hcp_var))]:
            ax.grid(axis="y",color=LIGHT)
            ax.scatter(b.alignment,fe,s=16,c=CYAN,lw=0)
            ax.scatter(b.alignment,hcp,s=19,marker="+",c=RUST,lw=1.)
            ax.set_xticks([0,.25,.5,.75,1])
            ax.set_xlim(-.03,1.03)
            ax.margins(y=.15)
        axes[1,j].set_xlabel(r"Alignment   $|\mathbf{c}\cdot\mathbf{e}_3|$")
    axes[0,0].set_ylabel("Mean σ₃₃  (MPa)")
    axes[1,0].set_ylabel("SD of σ₃₃  (MPa)")
    fig.legend(axes[0,0].collections, ["FE pooled by orientation","HCP1A"], ncol=2,loc="lower center")
    export(fig, folder, "conditioning")


def decomposition(neigh, folder):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.45))
    fig.subplots_adjust(left=.07,right=.97,top=.865,bottom=.26,wspace=.2)
    for ax, K in zip(axes, (298, 773)):
        a = neigh[(neigh.K == K) & (neigh.region == "all") & (neigh.family == "classes")]
        a = a.sort_values(["r","orientation"], ascending=[False,True])
        x = np.array([0,1,2,3.6,4.6,5.6])
        base = np.zeros(len(a))
        for field,col in zip(["within_grain","same_run","across"],[CYAN, INK, GOLD]):
            y = a[field+"_33_33"].to_numpy()
            ax.bar(x, y, bottom=base, width=.68, color=col)
            base += y
        ax.scatter(x, a.hcp_var, marker="D", s=33, c=RUST, ec="white", lw=.6, zorder=4)
        ax.set(xticks=x, xticklabels=["A","B","C"]*2, ylim=(0,None))
        ax.set_title(f"{K} K     Variance  (MPa²)",loc="left")
        for xx,label in [(1, "Cube"), (4.6, "Flat")]:
            ax.text(xx,-.17,label,ha="center",transform=ax.get_xaxis_transform())
        ax.grid(axis="y",color=LIGHT)
    fig.legend([*axes[0].containers, axes[0].collections[0]],
               ["Within grain","Among grains","Across assignments","HCP1A total"],
               loc="lower center", ncol=4, columnspacing=1.35, fontsize=8.8)
    export(fig, folder, "variance")


def tension(df, folder):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.25))
    fig.subplots_adjust(left=.21,right=.96,top=.88,bottom=.22,wspace=.24)
    for j,(ax, key, label) in enumerate(zip(axes, ("E_GPa","sd"), ("E₃  (GPa)","SD of σ₃₃  (MPa)"))):
        ax.set_title(label, loc="left")
        ax.grid(axis="x", color=LIGHT)
        for i,(K,r) in enumerate(SETTINGS):
            y = 3-i
            h = rows(df,K,r,"HCP","T3").iloc[0][key]
            f = rows(df,K,r,"reconstructed","T3",8).iloc[0][key]
            ax.plot([h,f], [y,y],c=GRAY,lw=1.3)
            ax.scatter(h,y,s=45,c=RUST,marker="D",ec="white",lw=.6,zorder=3)
            ax.scatter(f,y,s=50,c=CYAN,ec="white",lw=.6,zorder=4)
        ax.set(yticks=[3,2,1,0],yticklabels=LABELS if j==0 else [],ylim=(-.5,3.5))
        ax.margins(x=.15)
    fig.legend(axes[0].collections[:2],["HCP1A", "FE, m = 8"],loc="lower center",ncol=2)
    export(fig, folder, "tension")


def equations(folder):
    blocks = {
        "elastic": [r"$\Delta_r=S^{(r)}-\widetilde{S},\quad B_r=(I+Q\Delta_r)^{-1},\quad"
                    r"\sum_r c^{(r)}\Delta_r B_r=0$",
                    r"$\mu_r=B_r\,\overline{\sigma},\qquad M_r=B_r\,Y\,B_r^\mathsf{T},\qquad "
                    r"V_r=M_r-\mu_r\mu_r^\mathsf{T}$"],
        "variance-law": [r"$\mu=\sum_q w_q s_q,\quad M=\sum_q w_q s_q s_q^\mathsf{T},"
                         r"\quad V=\sum_q w_q(s_q-\mu)(s_q-\mu)^\mathsf{T}$",
                         r"$V=\sum_r c^{(r)}V_r+\sum_r c^{(r)}(\mu_r-\mu)(\mu_r-\mu)^\mathsf{T}$"],
        "stress": [r"$C_{:j}=\langle s\rangle_j/10^{-3},\quad e=C^{-1}\,s^\star,"
                   r"\qquad s_q(e)=\sum_{j=1}^6 (e_j/10^{-3})\,s_{qj}$"],
        "work": [r"$W=\frac{1}{2}\sum_q w_q\,s_q^\mathsf{T}e_q"
                 r"=\frac{1}{2\,\Omega}\sum_b R_b\cdot u_b=\frac{1}{2}\,\mu^\mathsf{T} e$"]}
    for name, lines in blocks.items():
        fig=plt.figure(figsize=(WIDTH,.50*len(lines)))
        for i,line in enumerate(lines):
            fig.text(.5,1-(i+.5)/len(lines),line,ha="center",va="center",fontsize=13)
        export(fig,folder,name)


def make(data, folder):
    df = pd.read_csv(data/"responses.csv")
    neigh = pd.read_csv(data/"neighborhoods.csv.gz")
    geometry(data,folder)
    sections(data,folder)
    arrangements(df,folder)
    refinement(df,folder)
    conditions(neigh,folder)
    decomposition(neigh,folder)
    tension(df,folder)
    equations(folder)
