"""Audit every numeric table cell, the captions and the reported envelope."""
from pathlib import Path
from collections import Counter
import sys
import pandas as pd
import pymupdf


def audit(root):
    pdf=pymupdf.open(root/"HCP1D-Report.pdf")
    assert len(pdf)==4
    text=[" ".join(p.get_text().replace("−","-").split()) for p in pdf]
    data=root/"data"
    pairs=pd.read_csv(data/"pairs.csv", float_precision="round_trip")
    dist=pd.read_csv(data/"arrangements.csv", float_precision="round_trip")
    pools=pd.read_csv(data/"placement.csv", float_precision="round_trip")
    timing=pd.read_csv(data/"timing.csv", float_precision="round_trip")
    values=[[],[],[],[]]
    def add(page,*items):
        values[page-1].extend(map(str,items))
    def f(x): return f"{x:.3f}"
    for k,r in [(773,.2),(773,1.),(298,.2),(298,1.)]:
        g=pairs[(pairs.K==k)&(pairs.r==r)]
        t=g[g.load=="T3"].sort_values("m")
        u,v=t.iloc[-2],t.iloc[-1]
        b=g[(g.m==v.m)&(g.load=="E33")&(g.perm==0)].iloc[0]
        for j in ("affine","periodic","hcp"):
            add(1,f(v["sd_"+j]))
            add(2,f(v["E_GPa_"+j]))
        add(1,f"{v.sd_delta:+.3f}",f"{v.sd_a_gap_pct:+.1f}%",f"{v.sd_p_gap_pct:+.1f}%")
        add(2,f(b.C33_GPa_affine),f(b.C33_GPa_periodic))
        for q in ("sd_affine","sd_periodic","E_GPa_affine","E_GPa_periodic"):
            add(2,f"{v[q]-u[q]:+.4f}")
        a=dist[(dist.K==k)&(dist.r==r)&(dist.metric=="sd")].set_index("kind")
        add(3,f(a.loc["affine","mean"]),f(a.loc["periodic","mean"]),f"{a.loc['delta','mean']:+.3f}",
            f(a.loc["delta","halfwidth95"]),f"{a.loc['pct','mean']:+.1f}%")
        if (k,r)==(773,.2):
            for j in ("affine","periodic","hcp"):
                add(1,f(v["sd_"+j]))
                for q in ("sd","within","between","E_GPa"):
                    add(4,f(v[q+"_"+j]))
            add(1,f"{v.sd_delta:+.3f}",f"{v.sd_pct:+.1f}%",f"{v.sd_a_gap_pct:+.1f}%",f"{v.sd_p_gap_pct:+.1f}%")
            share=100*(v.between_periodic**2-v.between_affine**2)/(v.sd_periodic**2-v.sd_affine**2)
            add(4,f"{share:.1f}%")
            assert ("increases" in text[0]) == (v.sd_delta>0)
            assert f"m = {int(v.m)}" in text[0]
    for _,x in pools[(pools.K==773)&(pools.r==.2)].iterrows():
        add(3,*[f(x[k+"33_33"]) for k in ("total","orientation","placement","within")])
    add(4,f"{timing.free_N.max():.2e}",f"{timing.jump_mm.max():.2e}",
        str((timing.family=="ti").sum()),str((timing.family!="ti").sum()))
    for page,(p,requested) in enumerate(zip(text,values,strict=True),1):
        for value,count in Counter(requested).items():
            assert p.count(value)>=count,(page,value,count,p)
        for block in pdf[page-1].get_text("blocks"):
            assert block[0]>=0 and block[2]<pdf[page-1].rect.width,(page,block)
    print("PDF pages",len(pdf),"numeric checks",sum(map(len,values)))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
