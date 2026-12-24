"""Independent field reductions in x-fast order. Retain cross-load moments."""
from pathlib import Path
import hashlib,gzip,json,sys
import numpy as np


def read(p):
    with gzip.open(p,'rt') as f: return json.load(f)


def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(x,y,floor=2.e-8):
    np.testing.assert_allclose(x,y,atol=floor,rtol=1.e-9)


def check_cases(root,out):
    out.mkdir()
    plan=json.loads((root/"selection.json").read_text())
    result={}
    for path in sorted((root/"cases").glob("ti-*.json.gz")):
        if path.name.endswith(".pair.json.gz"):continue
        job=read(path)
        cell=job["requested"]["cell"]
        m=cell["m"]
        key=path.name.removesuffix(".json.gz")
        field=root/"fields"/(key+".npy")
        assert digest(field)==job["field_digest"]
        raw=np.load(field,allow_pickle=False)
        vol=raw[:,0]
        check(vol,1/(512*m**3),1.e-17)
        check(np.sum(vol),1.,1.e-12)
        s=raw[:,7:]
        check(np.average(s,axis=0,weights=vol),job["stress"])
        check(np.cov(s.T,aweights=vol,ddof=0),job["cov"])
        check(np.average(np.sum(raw[:,1:7]*s,axis=1),weights=vol)/2,job["energy"],1.e-11)
        # Each orientation appears once, with 8m^3 equally weighted samples.
        grains=s.reshape(4,m,4,m,4,m,8,6).transpose(0,2,4,1,3,5,6,7).reshape(64,-1,6)
        order=plan["map_by_grain_1_based"]["P%02d"%cell["perm"]]
        y=grains[np.argsort(order)]
        check(y.mean(axis=1),job["class"]["mean"])
        check([np.cov(g.T,bias=True) for g in y],job["class"]["cov"])
        result[key]=dict(sum=float(vol.sum()),weight=float(vol[0]),stations=len(vol),field=digest(field))
    for path in sorted((root/"cases").glob("ti-*.pair.json.gz")):
        pair=read(path)
        for bc in ("affine","periodic"):
            tag=path.name.split(".pair")[0]+"-"+bc
            def col(load):
                return np.load(root/"fields"/(tag+"-"+load+".npy"),mmap_mode="r",allow_pickle=False)
            v=np.stack([col(k)[:,7:] for k in ("E11","E22","E33","G12","G13","G23")],axis=2)
            n=round((len(v)/512)**(1/3))
            stress=v.reshape(4,n,4,n,4,n,8,36).transpose(0,2,4,1,3,5,6,7).reshape(64,-1,36)
            # 36 components = physical stress by basis. Off-diagonal blocks carry
            # cross-load products needed for prescribed-stress reconstruction.
            avg=stress.mean(axis=1)
            cov=np.stack([np.cov(g.T,bias=True) for g in stress])
            np.savez_compressed(out/(tag+".npz"),mean=avg,cov=cov)
            direct=col("MIX")
            combo=np.einsum("ijk,k->ij",v,np.array(plan["direct_loads"]["MIX"])*1000)
            check(combo,direct[:,7:],2.e-7)
            result[tag+"-MIX"]["independent_max_MPa"]=float(abs(combo-direct[:,7:]).max())
    (out/"witness.json").write_text(json.dumps(result,indent=1))


if __name__=="__main__":
    check_cases(*map(Path,sys.argv[1:]))
