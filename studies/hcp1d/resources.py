"""Report the measured m=4 and pilot envelope before admitting a larger pair."""
import gzip,json,sys
from pathlib import Path
import shutil


def profile(root,m,pilot=False):
    metrics = {}
    for bc in ("affine","periodic"):
        records=[]
        for f in (root/"cases").glob(f"ti-*-m{m}-p00-{bc}-*.json.gz"):
            x=json.loads(gzip.decompress(f.read_bytes()))
            t=x["timing"]
            s=x["performance"]["petsc"]
            records.append(dict(rss_GiB=t["rss_KiB"]/2**20,wall_s=t["wall_s"],
                                bytes=t["bytes"],nnz=s["nonzeros"],fill=s["fill_ratio"],
                                factors=s["factor_nonzeros"],unknowns=x["reduced_dofs"],
                                mumps_MB=x["backend"].get("mumps_factorization_memory_megabytes")))
        assert len(records)>=(1 if pilot else 28)
        metrics[bc] = {k:max(d[k] for d in records if d[k]!=None) for k in records[0]
                       if any(d[k]!=None for d in records)}
        metrics[bc]["cases"]=len(records)
    return metrics


def gate(root,fine):
    measured=profile(root,4)
    if fine:
        observed=profile(root,8,True)
        # Mapped data and layout are fixed at m=8. Leave 50% growth for pivot variation.
        forecast=max(d["rss_GiB"] for d in observed.values())*1.5
    else:
        observed=None
        # A structured 3D direct factor mesh doubling suggests area-squared
        # storage growth. Apply to the *whole* RSS and allow a further 25%.
        forecast=max(d["rss_GiB"] for d in measured.values())*20
    available=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])/2**20
    free=shutil.disk_usage(root).free/2**30
    admitted=available>max(17,forecast/.65) and free>32+12
    print(json.dumps(dict(m4=measured,m8=observed,estimate_GiB=forecast,available_GiB=available,
                          disk_free_GiB=free,admitted=admitted),indent=2))
    if not admitted:
        raise SystemExit("Hold fine work pending resource review")


if __name__=="__main__":
    gate(Path(sys.argv[1]),"--after-pilot" in sys.argv)
