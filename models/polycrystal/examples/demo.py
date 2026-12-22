"""Apply 100 MPa along sample axis 3. Compare the same grains at two temperatures."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from point import uniform_axes, call, columns, names, upper, random_grains, properties, load_grains, write_card

navy, teal, gold, red = "#183551", "#00796F", "#B66A17", "#AC442C"
plt.rcParams.update({"text.color":navy,"axes.labelcolor":navy,"xtick.color":navy,
                     "ytick.color":navy,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#B5C6CF","font.size":10,
                     "pdf.fonttype":42})
shapes = {"sphere":(1,1,1), "oblate":(1,1,.2), "laminate":(1,1,0)}
titles = {"sphere":"Sphere", "oblate":"Oblate   1 : 1 : 0.2"}
target = np.array([0.,0.,100.,0.,0.,0.])
temperatures = [298,773]

def experiment(grains, out):
    w = grains[:,0]/grains[:,0].sum()
    q = grains[:,1:]/np.linalg.norm(grains[:,1:],axis=1)[:,None]
    cosine = np.abs(1-2*(q[:,1]**2+q[:,2]**2))
    stats, samples = [], {}
    for shape,axes in shapes.items():
        p = properties(grains,axes=axes)
        write_card(out/f"{shape}.inp",p)
        for K in temperatures:
            # A zero-strain call supplies the complete engineering tangent.
            # Solve for all six strains to leave five stresses exactly free.
            L = call(p,np.zeros(6),K)[1]
            e = np.linalg.solve(L,target)
            s,_,_,energy,means,second = call(p,e,K)
            np.testing.assert_allclose(s,target,atol=1e-10)
            np.testing.assert_allclose(w@means,target,atol=1e-9)
            cov = second-means[:,:,None]*means[:,None,:]
            if np.linalg.eigvalsh(cov).min() < -1.e-12 * (s@s):
                raise ValueError("Indefinite stress covariance")
            between = (means-s).T@(w[:,None]*(means-s))
            within = np.einsum("r,rij->ij",w,cov)
            total = np.einsum("r,rij->ij",w,second)-np.outer(s,s)
            np.testing.assert_allclose(total,between+within,atol=2e-8)
            # Tiny negative variances can arise when subtracting equal numbers.
            variances = np.array([between[2,2],within[2,2],total[2,2]])
            if np.min(variances) < -1.e-12 * (s@s):
                raise ValueError("Negative axial variance")
            sd = np.sqrt(np.maximum(0, variances))
            stats.append([shape,K,s[2]/e[2]/1000, w@means[:,2],*sd,energy,*e])
            samples[shape,K] = means,cov
            label = f"{shape}_{K}K"
            head = ["r","fraction","abs_cos_c_axis"]+["mean_"+i for i in names]
            head += [tag+names[i]+"_"+names[j] for tag in ("raw_","cov_") for i,j in zip(*upper)]
            values = np.column_stack((np.arange(1,len(w)+1),w,cosine,means,
                                      second[:,upper[0],upper[1]],cov[:,upper[0],upper[1]]))
            np.savetxt(out/f"{label}.csv",values,delimiter=",",header=",".join(head),comments="",fmt="%.14g")
            np.savetxt(out/f"{label}_tangent.csv",L,delimiter=",",header=",".join(names),comments="")
    with open(out/"summary.csv","w") as f:
        writer=csv.writer(f)
        writer.writerow(["shape","K","E3_GPa","mean33_MPa","between_sd_MPa","within_rms_MPa",
                         "total_sd_MPa","SSE_MPa","e11","e22","e33","gamma12","gamma13","gamma23"])
        writer.writerows(stats)
    for row in stats:
        print("%-10s %3d K   E3 %8.3f GPa   mean %7.3f   between %6.3f   within %6.3f   total %6.3f MPa" % tuple(row[:7]))
    return samples,cosine,w

def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DFE8EB",lw=.7)
    ax.tick_params(axis="both",length=0,pad=5)

def figures(out,samples,cosine,w):
    fig,axes = plt.subplots(2,2,figsize=(9,5.5),sharex="row",sharey="row",layout="constrained")
    for i,K in enumerate(temperatures):
        vals = np.concatenate([samples[sh,K][0][:,2] for sh in titles])
        bins = np.linspace(vals.min()-.1,vals.max()+.1,26)
        for j,sh in enumerate(titles):
            ax = axes[i,j]
            style(ax)
            ax.hist(samples[sh,K][0][:,2],bins=bins,weights=100*w,
                    color=[teal,navy][j],rwidth=.92)
            ax.axvline(100,color=red,ls="--",lw=1.5)
            ax.set_title(titles[sh]+"   /   "+str(K)+" K",loc="left",weight="bold",fontsize=11)
            if j==0: ax.set_ylabel("Volume (%)")
            if i==1: ax.set_xlabel("Mean axial stress per orientation (MPa)")
    fig.savefig(out/"histograms.pdf")
    plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(10,5.4),layout="constrained")
    for j,ax in enumerate(axes.flat):
        style(ax)
        ax.hist(samples["sphere",298][0][:,j],bins=22,weights=w*100,color=teal,rwidth=.92)
        ax.axvline(target[j],color=red,lw=1.3,ls="--")
        ax.set_title("Stress "+names[j]+"  (MPa)",loc="left",weight="bold",fontsize=11)
        if j%3==0: ax.set_ylabel("Volume (%)")
    fig.savefig(out/"six_components.pdf")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,3.25),layout="constrained",sharey=True)
    for ax,sh in zip(axes,titles):
        style(ax)
        mean,cov=samples[sh,298]
        sd=np.sqrt(np.maximum(cov[:,2,2],0))
        ax.vlines(cosine,mean[:,2]-sd,mean[:,2]+sd,lw=.9,color="#96CFC7",alpha=.55)
        ax.scatter(cosine,mean[:,2],s=5,color=navy,linewidth=0)
        ax.axhline(100,color=red,lw=1,ls="--")
        ax.set_title(titles[sh],loc="left",weight="bold",fontsize=11)
        ax.set_xlabel(r"Alignment with load   $|\cos\theta|$")
    axes[0].set_ylabel("Axial stress (MPa)")
    fig.savefig(out/"orientation.pdf")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--uniform", type=int, help="Gauss order for uniform c-axes")
    choice.add_argument("--seed", type=int, help="replay 500 random orientations (default 2021)")
    choice.add_argument("--grains",type=Path,help="CSV with weight,qw,qx,qy,qz")
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.grains:
        grains=load_grains(args.grains)
    elif args.uniform is not None:
        grains=uniform_axes(args.uniform)
    else:
        grains=random_grains(seed=2021 if args.seed is None else args.seed)
    np.savetxt(args.out/"grains.csv",grains,delimiter=",",header=",".join(columns),comments="")
    figures(args.out,*experiment(grains,args.out))
