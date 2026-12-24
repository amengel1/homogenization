"""Serial analysis worker. Run one worker per output directory."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from fields import config, deck, extract
from host import atomic, available, digest, encode, identity, read
from model import BASIS, Cell, LOADS, constants
from moments import check, summarize, superpose
from selection import CONDITIONS, BCS

HERE = Path(__file__).resolve().parent


def loadcase(root, cell, bc, name):
    return root/"cases"/f"{cell.key}-{bc}-{name}.json.gz"


def inputs(root):
    fixed = root/"identity.json"
    info = identity()
    info["study"] = {s: digest(HERE/s) for s in ("fields.py", "selection.py", "paired_study.py")}
    info["manifest"] = digest(root/"selection.json")
    info["constants"] = {str(k):list(constants(k)) for k in (298,773)}
    if fixed.exists():
        assert encode(info) == encode(read(fixed)), "Restart identity changed"
    else:
        atomic(fixed, info)
    for path in ("cases","raw","fields","attempts"):
        (root/path).mkdir(exist_ok=True)
    return digest(fixed)


def solve(root, cell, bc, name, strain, signature):
    record = loadcase(root,cell,bc,name)
    key = record.name.split(".json")[0]
    path = root/"attempts"/key
    matrix = root/"fields"/(key+".npy")
    requested = dict(cell=asdict(cell), bc=bc, load=name, imposed=strain.tolist(), identity=signature)
    if record.exists():
        receipt = read(record)
        assert receipt["requested"] == requested
        assert digest(matrix)==receipt["field_digest"]
        return receipt
    if path.exists():
        raise RuntimeError(f"Unfinished attempt, inspect before resuming {path}")
    if available() < (17 if cell.m==8 else 11) or shutil.disk_usage(root).free < 32*2**30:
        raise RuntimeError("Resource hold, retry after release")
    path.mkdir()
    print(time.strftime("%FT%T"),key,flush=True)
    atomic(path/"request.json",requested)
    (path/"case.inp").write_text(deck(cell,strain,bc))
    (path/"job.toml").write_text(config(cell,bc))
    hashes = {f:digest(path/f) for f in ("case.inp","job.toml")}
    cmd = ["/usr/bin/time","-f","%M","-o","rss",os.environ["NAUTILUS"],
           "run","case.inp","--config","job.toml","--output-directory","out","--memory","65%"]
    start = time.monotonic()
    low = available()
    with (path/"solver.log").open("wb") as log, subprocess.Popen(
            cmd, cwd=path, stdout=log,stderr=subprocess.STDOUT) as proc:
        while proc.poll() is None:
            try:
                proc.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                low = min(low, available())
    timing = dict(wall_s=time.monotonic()-start, min_available_GiB=low, returncode=proc.returncode,
                  bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
                  cmd=cmd, rss_KiB=int((path/"rss").read_text().strip().splitlines()[-1]))
    atomic(path/"timing.json",timing)
    if proc.returncode:
        raise RuntimeError(f"Solver failed at {path}. Preserve all files.")
    result, fields = extract(cell,strain,bc,path)
    np.save(matrix,fields,allow_pickle=False)
    np.testing.assert_array_equal(np.load(matrix,allow_pickle=False),fields)
    data = dict(**result, requested=requested, timing=timing, files=hashes, field_digest=digest(matrix))
    atomic(record,data)
    assert encode(read(record))==encode(data)
    # Keep one pair of raw control examples and the primary m2 E33 pair.
    if (cell.family=="ortho" and name=="MIX") or (cell==Cell("ti",2,773,.2) and name=="E33"):
        path.rename(root/"raw"/key)
    else:
        # Only this job's freshly created scratch is disposable after both readbacks.
        shutil.rmtree(path)
    return data


def recover(root,cell,bc):
    def get(name):
        p = loadcase(root,cell,bc,name)
        x = read(p)
        matrix = root/"fields"/(p.name.split(".json")[0]+".npy")
        assert x["field_digest"]==digest(matrix)
        return x, np.load(matrix,mmap_mode="r",allow_pickle=False)
    records, columns = zip(*(get(name) for name in BASIS))
    C = np.array([x["stress"] for x in records]).T/.001
    errors = {}
    check(errors,"symmetry",C-C.T,np.max(abs(C)))
    smallest = np.linalg.eigvalsh((C+C.T)/2).min()
    assert smallest > 0
    def combine(e):
        return superpose(columns,e)
    mixed = combine(LOADS["MIX"])
    _, direct = get("MIX")
    for label, sl in (("strain",slice(1,7)),("stress",slice(7,None))):
        check(errors,"mixed_"+label,mixed[:,sl]-direct[:,sl],np.max(abs(direct[:,sl])))
    tensile = {}
    for j,target in enumerate(100*np.eye(6)[:3],1):
        e = np.linalg.solve(C,target)
        x = summarize(cell,e,combine(e),{})
        check(errors,f"T{j}_target",x["stress"]-target,100.)
        tensile[f"T{j}"]=x
    return dict(C=C,smallest=smallest,errors=errors,tensile=tensile)


def pair(root,cell,names,signature):
    for name in names:
        strain=LOADS[name]
        a,p = [solve(root,cell,bc,name,strain,signature) for bc in BCS]
        assert a["files"]["job.toml"]==p["files"]["job.toml"]
        assert p["energy"]<=a["energy"]*(1+2e-9)
    if all(loadcase(root,cell,b,k).exists() for b in BCS for k in LOADS):
        d = {bc:recover(root,cell,bc) for bc in BCS}
        gap = d["affine"]["C"]-d["periodic"]["C"]
        assert np.linalg.eigvalsh(.5*(gap+gap.T)).min()>=-1e-6
        if cell==Cell("ti",2,773,.2):
            target=read(root/"oracle.json")
            for bc,v in d.items():
                np.testing.assert_allclose(v["C"],target[bc]["C"],rtol=1e-9,atol=1.e-6)
                np.testing.assert_allclose(v["tensile"]["T3"]["cov"],target[bc]["covariance"],
                                           rtol=1e-9,atol=1.e-8)
        atomic(root/"cases"/(cell.key+".pair.json.gz"),d)
        print("T3",cell.key,[(b, .1/d[b]["tensile"]["T3"]["strain"][2],
                              np.sqrt(d[b]["tensile"]["T3"]["cov"][2,2])) for b in BCS],flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("m",type=int,choices=[1,2,4,8])
    parser.add_argument("ids",type=int,nargs="+",choices=range(len(CONDITIONS)))
    parser.add_argument("--permutations",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    root=args.root
    signature=inputs(root)
    for j in args.ids:
        K,r=CONDITIONS[j]
        if args.m==1:
            for tag in ("homogeneous","ortho"):
                pair(root,Cell(tag,1),LOADS,signature)
        elif args.permutations:
            assert args.m==4
            for i in range(1,11):
                pair(root,Cell("ti",4,K,r,i),["E33"],signature)
        else:
            pair(root,Cell("ti",args.m,K,r),["E33"] if args.pilot else ["E33",*(x for x in LOADS if x!="E33")],signature)
