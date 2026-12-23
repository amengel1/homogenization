"""Regenerate the brief and figures with the portable paired CSVs."""
from pathlib import Path
import json
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK="#102e40"
FA="#286388"
PE="#bd4f29"
HC="#198165"
GRAY="#46606e"
LINE="#d1dfe2"
plt.rcParams.update({"font.family":"Lato","font.size":10,"text.color":INK,"axes.labelcolor":GRAY,
                     "xtick.color":GRAY,"ytick.color":GRAY,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":LINE,"pdf.fonttype":42})
CONDITIONS=[(773,.2),(773,1.),(298,.2),(298,1.)]


def label(K,r):
    return str(int(K))+" K  "+("flat" if r==.2 else "cube")


def page(p,title,section):
    f=plt.figure(figsize=(8.5,11),facecolor="white")
    f.text(.078,.944,"HCP1D    /    TITANIUM    •    ISOTHERMAL ELASTICITY",fontsize=9,weight="bold",color=HC)
    f.text(.924,.944,section.upper(),ha="right",color=GRAY,fontsize=9)
    f.text(.075,.889,title,fontsize=22,weight="bold")
    f.add_artist(Line2D([.078,.924],[.061,.061],transform=f.transFigure,color=LINE))
    f.text(.078,.038,"64 grains     /     Matched projected C3D8 cells     /     One fixed texture",fontsize=9,color=GRAY)
    f.text(.924,.038,f"{p}    /    4",ha="right",fontsize=9,color=HC,weight="bold")
    return f


def note(f,y,s,width=94,size=10.7):
    f.text(.078,y,textwrap.fill(s,width),fontsize=size,va="top",linespacing=1.43,color=GRAY)


def title(f,y,s):
    f.text(.078,y,s,fontsize=12.2,weight="bold")


def table(f,y,heads,rows,x,step=.026):
    for i,row in enumerate([heads,*rows]):
        h=y-i*step
        for j,(v,xj) in enumerate(zip(row,x,strict=True)):
            f.text(xj,h,str(v),ha="right" if j else "left",va="center",fontsize=9.35,
                   color=GRAY if i==0 else INK,weight="bold" if not i or not j else "normal")
        f.add_artist(Line2D([.078,.924],[h-step*.5,h-step*.5],transform=f.transFigure,
                            color=LINE,lw=1 if not i else .45))


def figure(f,axes,path):
    from matplotlib.transforms import Bbox
    f.canvas.draw()
    box=Bbox.union([ax.get_tightbbox(f.canvas.get_renderer()) for ax in axes])
    f.savefig(path,bbox_inches=box.transformed(f.dpi_scale_trans.inverted()).padded(.13),dpi=200)


def make(root,out):
    data=root/"data"
    pairs=pd.read_csv(data/"pairs.csv", float_precision="round_trip")
    dist=pd.read_csv(data/"arrangements.csv", float_precision="round_trip")
    timing=pd.read_csv(data/"timing.csv", float_precision="round_trip")
    pooled=pd.read_csv(data/"placement.csv", float_precision="round_trip")
    t=pairs[pairs.load=="T3"]
    def series(K,r):
        return t[(t.K==K)&(t.r==r)].sort_values("m")
    best=[series(*k).iloc[-1] for k in CONDITIONS]
    z=best[0]
    def metric(x):return f"{x:.3f}"
    out.mkdir(exist_ok=True)
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    with PdfPages(out/"HCP1D-Report.pdf",metadata={"Title":"Titanium stress scatter under paired boundary conditions"}) as pdf:
        high=z.sd_periodic>z.sd_affine
        f=page(1,"Periodicity "+("increases" if high else "reduces")+" flat-cell scatter","Primary comparison")
        note(f,.858,f"At 773 K and 100 MPa along axis 3, the axial stress standard deviation changes by "
             f"{z.sd_delta:+.3f} MPa ({z.sd_pct:+.1f}% of affine) on the finest matched flat cell, m = {int(z.m)}. "
             f"The gap to HCP1A moves from {z.sd_a_gap_pct:+.1f}% to {z.sd_p_gap_pct:+.1f}%.")
        for x,name,value,color in zip([.078,.368,.658],["AFFINE","PERIODIC","HCP1A"],
                                          [z.sd_affine,z.sd_periodic,z.sd_hcp],[FA,PE,HC]):
            f.text(x,.761,name,color=color,weight="bold",fontsize=10)
            f.text(x,.721,f"{value:.3f} MPa",fontsize=20,weight="bold",color=color)
        title(f,.665,"Axial stress SD at matched macrostress   /   MPa")
        ax=f.add_axes([.275,.427,.628,.194])
        for i,v in enumerate(best):
            ax.plot([v.sd_affine,v.sd_periodic],[3-i]*2,color=LINE,lw=3)
        for bc,c,mk,name in [("affine",FA,"o","Affine"),("periodic",PE,"s","Periodic"),("hcp",HC,"D","HCP1A")]:
            ax.scatter([v["sd_"+bc] for v in best],[3,2,1,0],s=61 if bc=="affine" else 32,c=c,marker=mk,label=name,zorder=4)
        ax.set_xlim(left=0)
        ax.set_yticks([3,2,1,0],[label(*k) for k in CONDITIONS])
        ax.set_ylim(-.45,3.45)
        ax.grid(axis="x",color=LINE,alpha=.6)
        ax.legend(loc="lower left",bbox_to_anchor=(0,-.45),ncol=3,frameon=False)
        figure(f,[ax],figures/"scatter.png")
        table(f,.326,["Condition","m","Affine","Periodic","HCP1A","P − A","A gap","P gap"],
              [[label(v.K,v.r),int(v.m),metric(v.sd_affine),metric(v.sd_periodic),metric(v.sd_hcp),
                f"{v.sd_delta:+.3f}",f"{v.sd_a_gap_pct:+.1f}%",f"{v.sd_p_gap_pct:+.1f}%"] for v in best],
              [.078,.29,.381,.49,.59,.697,.81,.924])
        note(f,.181,"Each row uses the finest complete pair for the original placement P00. Both gaps use "
             "HCP1A as denominator. The full six-stress target allows all lateral and shear strains to relax. "
             "The flat case changes both the grain and specimen proportions to 1:1:0.2.")
        pdf.savefig(f);plt.close(f)

        f=page(2,"Stiffness and resolution","P00   /   matched stress")
        note(f,.858,"Young’s modulus E₃ follows from the full compliance under uniaxial stress. Confined C₃₃ "
             "uses a prescribed axial strain of 0.001 with every other strain zero. The two columns answer "
             "different mechanical questions.")
        title(f,.763,"Finest paired moduli   /   GPa")
        confined=pairs[(pairs.load=="E33")&(pairs.perm==0)]
        rows=[]
        for v in best:
            q=confined[(confined.K==v.K)&(confined.r==v.r)&(confined.m==v.m)].iloc[0]
            rows.append([label(v.K,v.r),int(v.m),*[metric(v["E_GPa_"+c]) for c in ("affine","periodic","hcp")],
                         metric(q.C33_GPa_affine),metric(q.C33_GPa_periodic)])
        table(f,.726,["Condition","m","E₃  A","E₃  P","E₃  HCP","C₃₃  A","C₃₃  P"],rows,
              [.078,.28,.396,.508,.635,.782,.924])
        title(f,.568,"How the two flat-cell predictions change with refinement")
        axes=[]
        for x,key,name in [(.155,"sd","Axial SD  /  MPa"),(.588,"E_GPa","E₃  /  GPa")]:
            ax=f.add_axes([x,.351,.326,.164])
            for c,color,mk in [("affine",FA,"o"),("periodic",PE,"s"),("hcp",HC,"D")]:
                a=series(773,.2)
                ax.plot(a.m,a[key+"_"+c],color=color,marker=mk,lw=1.7)
            ax.set_xticks(a.m,["m = "+str(int(k)) for k in a.m])
            ax.set_title(name,fontsize=10,weight="bold",color=INK)
            ax.grid(axis="y",color=LINE);axes.append(ax)
        figure(f,axes,figures/"refinement.png")
        title(f,.284,"Last mesh increment   /   change from the preceding m")
        rows=[]
        for k in CONDITIONS:
            u,v=series(*k).iloc[-2:].itertuples(index=False)
            rows.append([label(*k),f"{u.m} → {v.m}",*[f"{v._asdict()[q]-u._asdict()[q]:+.4f}" for q in
                         ("sd_affine","sd_periodic","E_GPa_affine","E_GPa_periodic")]])
        table(f,.251,["Condition","Mesh","SD A   MPa","SD P   MPa","E₃ A   GPa","E₃ P   GPa"],rows,
              [.078,.34,.491,.636,.775,.924],.024)
        note(f,.125,"Blue circles show affine, orange squares periodic and green diamonds HCP1A. Here m counts "
             "elements along each grain edge. The increments quantify mesh sensitivity without certifying a limit.",107,9.5)
        pdf.savefig(f);plt.close(f)

        f=page(3,"What varies with placement","Confined E33   /   m = 4")
        note(f,.858,"P01 through P10 reshuffle the same 64 orientations. Each pair shares one map. The target "
             "is now confined strain, so the macrostress varies. P00 is excluded from these ten-pair summaries.")
        title(f,.774,"Change in axial stress SD by assignment   /   periodic minus affine, MPa")
        ax=f.add_axes([.16,.567,.75,.167])
        for i,k in enumerate(CONDITIONS):
            a=pairs[(pairs.perm>0)&(pairs.K==k[0])&(pairs.r==k[1])].sort_values("perm")
            ax.scatter(i+np.linspace(-.185,.185,10),a.sd_delta,color=FA,s=19)
            ax.plot([i-.245,i+.245],[a.sd_delta.mean()]*2,color=PE,lw=2.3)
        ax.axhline(0,lw=.7,color=GRAY)
        ax.set_xticks(range(4),[label(*k) for k in CONDITIONS])
        ax.grid(axis="y",color=LINE,alpha=.55)
        figure(f,[ax],figures/"placement.png")
        rows=[]
        for k in CONDITIONS:
            g=dist[(dist.K==k[0])&(dist.r==k[1])&(dist.metric=="sd")].set_index("kind")
            v=g.loc["delta"]
            rows.append([label(*k),metric(g.loc["affine","mean"]),metric(g.loc["periodic","mean"]),
                         f"{v['mean']:+.3f}",metric(v.halfwidth95),f"{g.loc['pct','mean']:+.1f}%"])
        table(f,.499,["Condition","Mean A","Mean P","Mean Δ","± 95%","Mean %"],rows,
              [.078,.368,.502,.64,.782,.924])
        note(f,.361,"Dots run left to right in assignment order. Bars are paired means. Half-widths use t with "
             "9 degrees of freedom and sample SD divided by √10. Percentages average the ten changes relative to "
             "each affine result. These intervals describe placement sampling conditional on this texture.",102,9.8)
        title(f,.268,"Pooled 773 K flat-cell variance   /   MPa²")
        g=pooled[(pooled.K==773)&(pooled.r==.2)]
        table(f,.231,["Boundary","Within grain","Placement","Orientation","Total"],
              [[v.bc.title(),*[metric(v[q+"33_33"]) for q in ("within","placement","orientation","total")]]
               for _,v in g.iterrows()],[.078,.405,.58,.754,.924])
        note(f,.133,"Variance separates variation inside each grain, shifts of each orientation’s mean across "
             "placements and differences among orientation means. One placement alone cannot identify the middle term.",108,9.4)
        pdf.savefig(f);plt.close(f)

        f=page(4,"What the comparison establishes","Checks and scope")
        title(f,.828,"Matched stress   /   where scatter comes from")
        a=best[0]
        table(f,.786,["773 K flat","Within SD","Between SD","Total SD","E₃   GPa"],
              [[name,*[metric(a[q+"_"+c]) for q in ("within","between","sd","E_GPa")]]
               for c,name in [("affine","Affine"),("periodic","Periodic"),("hcp","HCP1A")]],
              [.078,.39,.58,.75,.924])
        share=100*(a.between_periodic**2-a.between_affine**2)/(a.sd_periodic**2-a.sd_affine**2)
        note(f,.666,f"SDs are in MPa. Variances add. Changes between grains account for {share:.1f}% of the "
             "increase in total variance. P00 places each orientation in one grain. HCP1A’s conditional "
             "variance can include environments absent from a single placement.")
        title(f,.557,"Common solver and independent checks")
        tf=timing.query("family=='ti'")
        controls=timing.query("family!='ti'")
        note(f,.527,f"One Release executable ran {len(tf)} titanium jobs and {len(controls)} study controls. "
             "The projected eight-node brick uses eight physical quadrature weights. Six virgin engineering "
             "strain columns produce each unsymmetrized stiffness. A seventh mixed strain checks all station "
             "fields directly. Axes use active rotations and stresses use physical shear.")
        note(f,.413,f"Maximum periodic jump error was {timing.jump_mm.max():.2e} mm. The largest final free "
             f"residual was {timing.free_N.max():.2e} N. An independent modulo-node assembly checked the flat "
             "773 K m = 2 stiffness and stress covariance. At identical imposed strain, the periodic energy "
             "cannot exceed affine energy beyond numerical uncertainty. No such ordering applies to SD or to "
             "energies at different strains.")
        title(f,.274,"Interpretation limits")
        note(f,.244,"This is isothermal elasticity at temperature-selected constants, without expansion or slip. "
             "Periodicity changes the admissible fluctuations but repeats a finite cell. Texture sampling, finite "
             "size, outer aspect ratio and the difference between rectangular and ellipsoidal environments "
             "remain. The two shapes cannot isolate grain shape alone.")
        note(f,.132,"HCP1A uses the elastic specialization of Das and Ponte Castañeda (2021), Eqs. 36–41. "
             "The companion tables include both transverse tensions, every stress covariance and the original paired loads.",108,9.4)
        pdf.savefig(f);plt.close(f)


if __name__=="__main__":
    make(*map(Path,sys.argv[1:]))
