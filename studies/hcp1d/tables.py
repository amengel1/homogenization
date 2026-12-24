"""Build paired physical tables. MPa, mm, N and true stress in host order."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

from host import atomic,read
from model import BASIS,LABELS,E_NAMES,S_NAMES,Cell,population
from selection import BCS,CONDITIONS
from reference import response,verify,DIRECTIONS

COMP = [i+"_"+j for i in LABELS for j in LABELS]
KEY = ["K","r","m","perm","load"]


def mat(label,matrix):
    return dict(zip((label+s for s in COMP),np.ravel(matrix),strict=True))


def flatten(x,bc,K,r,m,perm,name,C,rows,groups):
    header = dict(K=K,r=r,m=m,perm=perm,load=name,bc=bc)
    i = int(name[1])-1 if name.startswith("T") else 2
    e = x["strain"]
    s = x["stress"]
    stats = x["class"]
    ms = [np.array(q) for q in (x["cov"],stats["within"],stats["between"])]
    np.testing.assert_allclose(ms[0],ms[1]+ms[2],rtol=2e-9,atol=1e-8)
    sd,within,between = (np.sqrt(max(0.,a[i,i])) for a in ms)
    rows.append(dict(**header,E_GPa=.1/e[i] if name.startswith("T") else None,
                     C33_GPa=C[2,2]/1000 if C is not None else s[2] if name=="E33" else None,
                     sd=sd,within=within,between=between,energy=x["energy"],
                     **dict(zip(E_NAMES,e)),**dict(zip(S_NAMES,s)),**mat("cov",ms[0]),
                     **mat("within",ms[1]),**mat("between",ms[2]),**mat("raw",x["raw"])))
    ordering = np.argsort(Cell("ti",m,K,r,perm).classes())+1
    for j,(key,w,mu,cov) in enumerate(zip(stats["keys"],stats["volume"],stats["mean"],stats["cov"],strict=True)):
        assert j==int(key)
        groups.append(dict(**header,orientation=j+1,grain=ordering[j] if m else None,
                           fraction=w,**dict(zip(S_NAMES,mu)),**mat("cov",cov)))


def pool(g):
    arr = g.query("m==4 and perm>0 and load=='E33'")
    for (K,r,bc),block in arr.groupby(["K","r","bc"]):
        assert len(block)==640 and set(block.perm)==set(range(1,11))
        z = block.sort_values(["orientation","perm"])
        means = z[S_NAMES].to_numpy().reshape(64,10,6)
        cov = z[["cov"+s for s in COMP]].to_numpy().reshape(64,10,6,6)
        np.testing.assert_allclose(z.fraction,1/64)
        within = cov.mean(axis=(0,1))
        placement = np.mean([np.cov(v.T,bias=True) for v in means],axis=0)
        orientation = np.cov(means.mean(axis=1).T,bias=True)
        total = within+placement+orientation
        # Alternative decomposition by realization instead of orientation.
        centers = means.mean(axis=0)
        macro = np.cov(centers.T,bias=True)
        within_realizations = within+np.mean([np.cov(v.T,bias=True) for v in means.transpose(1,0,2)],axis=0)
        np.testing.assert_allclose(total,macro+within_realizations,atol=1e-8)
        yield dict(K=K,r=r,bc=bc,**dict(zip(S_NAMES,means.mean(axis=(0,1)))),
                   **mat("within",within),**mat("placement",placement),**mat("orientation",orientation),
                   **mat("total",total),**mat("macro",macro),**mat("per_cell",within_realizations))


def paired(df):
    cols=["sd","within","between","energy","E_GPa","C33_GPa","s33"]
    refs=df.loc[df.bc=="HCP"].set_index(["K","r","load"])
    for key,block in df[df.m>0].groupby(KEY):
        assert len(block)==2 and set(block.bc)==set(BCS)
        a,p=(block[block.bc==x].iloc[0] for x in BCS)
        row=dict(zip(KEY,key))
        ref=refs.loc[(a.K,a.r,a.load)] if (a.K,a.r,a.load) in refs.index else None
        for col in cols:
            x,y=a[col],p[col]
            if pd.isna(x):
                continue
            row.update({f"{col}_affine":x,f"{col}_periodic":y,f"{col}_delta":y-x,
                        f"{col}_pct":100*(y-x)/x if abs(x)>1.e-9 else None})
            if ref is not None and pd.notna(ref[col]):
                z=ref[col]
                row.update({f"{col}_hcp":z,f"{col}_a_gap_pct":100*(x-z)/z if abs(z)>1.e-9 else None,
                            f"{col}_p_gap_pct":100*(y-z)/z if abs(z)>1.e-9 else None})
        if not a.load.startswith("T"):
            assert p.energy<=a.energy*(1+2.e-9)
        yield row


def distributions(pairs):
    for (K,r),g in pairs[pairs.perm>0].groupby(["K","r"]):
        assert len(g)==10 and set(g.perm)==set(range(1,11))
        for field in ["sd","within","between","energy","C33_GPa"]:
            for kind in ["affine","periodic","delta","pct"]:
                x=g[field+"_"+kind]
                se=x.std()/np.sqrt(len(x))
                yield dict(K=K,r=r,metric=field,kind=kind,n=len(x),mean=x.mean(),low=x.min(),
                           high=x.max(),sample_sd=x.std(),se=se,halfwidth95=se*t.ppf(.975,len(x)-1))


def build(root,out):
    rows,groups,timing,matrices=[],[],[],[]
    out.mkdir()
    refs,checks=verify()
    atomic(out/"hcp_checks.json",checks)
    DIRECTIONS["T2"]=[0,1,0]
    for K,r in CONDITIONS:
        for name in ("T1","T2","T3","E33","MIX"):
            x=response(population(),K,r,name)
            if name=="T2":
                alt=response(population(),K,r,name,20)
                np.testing.assert_allclose(x["cov"],alt["cov"],atol=1e-7)
            flatten(x,"HCP",K,r,0,0,name,x["C"],rows,groups)
        matrices.append(dict(K=K,r=r,m=0,bc="HCP",**mat("C",x["C"])))
    for path in sorted((root/"cases").glob("ti-*.pair.json.gz")):
        pair=read(path)
        sample=read(path.with_name(path.name.split(".pair")[0]+"-affine-E33.json.gz"))
        cell=Cell(**sample["requested"]["cell"])
        for bc in BCS:
            x=pair[bc]
            C=np.array(x["C"])
            matrices.append(dict(K=cell.K,r=cell.r,m=cell.m,bc=bc,
                                 **mat("C",C),**x["errors"],minimum=x["smallest"]))
            for name,v in x["tensile"].items():
                flatten(v,bc,cell.K,cell.r,cell.m,0,name,C,rows,groups)
    for path in sorted((root/"cases").glob("*.json.gz")):
        if ".pair." in path.name:
            continue
        x=read(path)
        info=x["requested"]
        c=Cell(**info["cell"])
        bc,name=info["bc"],info["load"]
        timing.append(dict(**info["cell"],bc=bc,load=name,**{k:v for k,v in x["timing"].items() if k!="cmd"},
                           free_N=x["free_residual_N"],**x["errors"],**x.get("periodic",{})))
        if c.family=="ti" and (c.m!=8 or (root/"cases"/(c.key+".pair.json.gz")).exists()):
            flatten(x,bc,c.K,c.r,c.m,c.perm,name,None,rows,groups)
    df=pd.DataFrame(rows)
    g=pd.DataFrame(groups)
    pairs=pd.DataFrame(paired(df))
    assert not df.duplicated(KEY+["bc"]).any()
    files={"responses":df,"conditional":g,"timing":pd.DataFrame(timing),
           "stiffness":pd.DataFrame(matrices),"pairs":pairs,
           "placement":pd.DataFrame(pool(g)),"arrangements":pd.DataFrame(distributions(pairs))}
    for name,data in files.items():
        data.to_csv(out/(name+".csv"+(".gz" if name=="conditional" else "")),index=False)
    print(pairs.query("load=='T3'")[["K","r","m","sd_affine","sd_periodic","sd_hcp","sd_a_gap_pct","sd_p_gap_pct"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    build(args.root,args.out)
