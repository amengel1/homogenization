"""One serial native solve at a time. Completed reductions are atomic receipts."""
import contextlib
from dataclasses import asdict
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from model import HERE, LABELS, EXAMPLES, config, deck, tensor
from moments import check, independent, quadrature, summarize

GIB = 2**30
NATIVE = "projected_small_displacement_hex8"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, default=lambda a: a.tolist(), allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode()


def atomic(path, obj):
    tmp = path.with_suffix(".partial")
    data = encode(obj)
    tmp.write_bytes(gzip.compress(data, compresslevel=3, mtime=0) if path.suffix == ".gz" else data)
    tmp.replace(path)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def fingerprint(files):
    return {p.name: digest(p) for p in files}


def identity():
    solver = Path(os.environ["NAUTILUS"]).resolve(strict=True)
    library = Path(os.environ["HCP_LIBRARY"]).resolve(strict=True)
    profiles = json.loads(subprocess.check_output([solver, "profiles"]))
    assert profiles["dense"] and profiles["serial_petsc"]
    deps = {}
    for line in subprocess.check_output(["ldd", solver], text=True).splitlines():
        if " => /" in line:
            name, path = line.split(" => ")
            deps[name.strip()] = digest(path.split()[0])
    files = [HERE/x for x in ("model.py", "moments.py", "host.py")]
    files += [EXAMPLES/"point.py", EXAMPLES/"weighted.csv"]
    return dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                profiles=profiles, dependencies=deps, hashes=fingerprint([*files, solver, library]))


def available():
    mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    return int(mem)/2**20


@contextlib.contextmanager
def admission(root, elements):
    heavy = elements >= 4096
    large = elements >= 16000
    lock = Path.home()/".cache/nautilus-hcp/overnight-heavy.lock"
    if heavy:
        lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") if heavy else contextlib.nullcontext() as handle:
        for retry in range(1800):
            if shutil.disk_usage(root).free < 30*GIB:
                raise RuntimeError("Insufficient disk headroom")
            ready = available() > (17 if large else 11 if heavy else 9)
            if ready and heavy:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    ready = False
            if ready:
                yield
                return
            if retry % 30 == 0:
                print("Waiting for headroom or overnight lock", flush=True)
            time.sleep(4)
        raise TimeoutError("Resume when resources are available")


def execute(path, elements):
    cmd = ["/usr/bin/time", "-f", "%M", "-o", "rss_kib", os.environ["NAUTILUS"],
           "run", "case.inp", "--config", "job.toml", "--output-directory", "out"]
    if not os.getenv("NAUTILUS_MEMORY"):
        cmd.extend(["--memory", "65%"])
    with admission(path, elements), (path/"solver.log").open("w") as log:
        start = time.monotonic()
        mem = available()
        with subprocess.Popen(cmd, cwd=path, stdout=log, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    mem = min(mem, available())
        wall = time.monotonic()-start
        if proc.returncode:
            raise RuntimeError(f"Failed in {path} (see solver.log)")
    return dict(wall_s=wall, rss_KiB=int((path/"rss_kib").read_text()),
                min_available_GiB=mem, free_GiB=shutil.disk_usage(path).free/GIB,
                bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
                command=cmd[6:])


def extract(cell, strain, path):
    out = path/"out"
    frame = out/"step-1-increment-1"
    rec = read(out/"receipt.json")
    assert rec["preflight"]["status"] == "static_admitted"
    assert rec["status"] == rec["solver_status"] == rec["publication_status"] == "completed"
    assert rec["published_increments"] == rec["accepted_increments"] == 1
    assert rec["cutbacks"] == rec["retries"] == 0
    assert rec["parallel_execution"]["effective_assembly_threads"] == 1
    backend = rec["backend"]
    xyz, bd, conn, _, edge = cell.mesh()
    res = rec["preflight"]["resources"]
    assert res["free_dofs"] == 3*(~bd).sum() and res["active_dofs"] == xyz.size
    if xyz.size > 256:
        assert backend["name"] == "petsc" and backend["method"] == "direct_lu"
        assert backend["factor_package"] == "mumps" and backend["mpi_ranks"] == 1
    else:
        assert backend["name"] == "dense"
    assert read(out/"solid-model.json")["profile"] == "native_oriented_orthotropic_and_compatible_elastic"
    meta = read(frame/"frame.json")
    assert meta["frame_kind"] == "accepted_increment" and meta["total_time"] == 1
    assert meta["step"] == meta["increment"] == 1
    errors = {}
    nodes = pd.read_csv(frame/"nodal.csv", float_precision="round_trip").sort_values("node_id")
    assert np.array_equal(nodes.node_id, np.arange(1, len(xyz)+1))
    for k in "123":
        assert np.array_equal(nodes["restrained"+k], bd) and (nodes["CF"+k] == 0).all()
    check(errors, "nodes", nodes[list("XYZ")].values-xyz, edge.min())
    u = nodes[["U1", "U2", "U3"]].to_numpy()
    rf = nodes[["RF1", "RF2", "RF3"]].to_numpy()
    check(errors, "affine_bc", u[bd]-xyz[bd]@tensor(strain, True), np.max(abs(u)))
    if cell.family == "ortho" and cell.m == 1:
        a, b = independent(cell, strain)
        check(errors, "numpy_u", u-a, np.max(abs(a)))
        check(errors, "numpy_rf", rf-b, np.max(abs(b)))

    columns = ["reference_weight"] + [k+l for k in "ES" for l in LABELS]
    data = pd.read_csv(frame/"points.csv", float_precision="round_trip",
                       usecols=["element_id", "native_point", "increment", "formulation",
                                "X", "Y", "Z", *columns])
    assert (data.increment == 1).all() and (data.formulation == NATIVE).all()
    ids = (data.element_id-1)*8+data.native_point
    order = np.argsort(ids.to_numpy())
    assert np.array_equal(ids.to_numpy()[order], np.arange(8*len(conn)))
    pos, _, w = quadrature(cell)
    check(errors, "coordinates", data[list("XYZ")].values[order]-pos, edge.min())
    fields = np.ascontiguousarray(data[columns].values[order])
    check(errors, "weights", fields[:, 0]-w, w)
    result = summarize(cell, strain, fields, errors)
    V, W = result["volume"], result["energy"]*result["volume"]
    energy = pd.read_csv(frame/"energy.csv", float_precision="round_trip")
    check(errors, "energy_file", energy[["ALLSE", "ALLIE", "ALLWK"]].values-W, W)
    check(errors, "reaction_work", .5*np.sum(u*rf)-W, W)
    force = np.linalg.norm(rf, axis=1).sum()
    check(errors, "net_force", rf.sum(axis=0), force)
    check(errors, "net_moment", np.cross(xyz, rf).sum(axis=0), force*xyz.max())
    check(errors, "boundary_stress", rf.T@xyz/V-tensor(result["stress"]), np.linalg.norm(result["stress"]))
    check(errors, "free_residual", meta["free_residual"], force)
    hashes = fingerprint([out/"receipt.json", frame/"frame.json", frame/"points.csv",
                          frame/"nodal.csv", frame/"energy.csv"])
    return dict(**result, backend=backend, resources=res, outputs=hashes,
                free_residual_N=meta["free_residual"]), fields


class Campaign:
    def __init__(self, root):
        if not __debug__:
            raise RuntimeError("Assertions must be enabled")
        self.root = root.resolve()
        for name in ("cases", "fields", "raw", "attempts"):
            (root/name).mkdir(parents=True, exist_ok=True)
        self.lease = (root/"runner.lock").open("a")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.identity = identity()
        manifest = root/"identity.json"
        if manifest.exists() and read(manifest) != self.identity:
            raise ValueError("Stale source, runtime or executable. Use a fresh run directory.")
        atomic(manifest, self.identity)
        self.pins = {Path(os.environ[k]).resolve(): self.identity["hashes"][Path(os.environ[k]).resolve().name]
                     for k in ("NAUTILUS", "HCP_LIBRARY")}

    def solve(self, cell, name, strain):
        case = cell.key+"-"+name
        path = self.root/"cases"/(case+".json.gz")
        array = self.root/"fields"/(case+".npy")
        inp, toml = deck(cell, strain).encode(), config(cell).encode()
        args = dict(cell=asdict(cell), load=name, requested=list(strain),
                    deck=hashlib.sha256(inp).hexdigest(), config=hashlib.sha256(toml).hexdigest())
        if path.exists():
            info = read(path)
            assert info["input"] == args and (not info["field_hash"] or digest(array) == info["field_hash"])
            return info
        assert all(digest(p) == expected for p, expected in self.pins.items())
        job = Path(tempfile.mkdtemp(dir=self.root/"attempts", prefix=case+"-"))
        (job/"case.inp").write_bytes(inp)
        (job/"job.toml").write_bytes(toml)
        atomic(job/"request.json", args)
        timing = execute(job, len(cell.mesh()[2]))
        result, fields = extract(cell, strain, job)
        keep = (cell.perm == 0 or (cell.K == 298 and cell.r == 1 and cell.family == "ti"))
        if keep:
            with array.with_suffix(".tmp").open("wb") as f:
                np.save(f, fields)
            array.with_suffix(".tmp").replace(array)
        result.update(input=args, timing=timing, field_hash=digest(array) if keep else None)
        atomic(path, result)
        assert encode(read(path)) == encode(result)
        if keep:
            assert np.array_equal(np.load(array, mmap_mode="r"), fields)
        if (cell.perm == 0 and name in {"MIX", "E33"} and cell.m <= 4):
            job.rename(self.root/"raw"/job.name)
        else:
            shutil.rmtree(job)
        print(case, f"{timing['wall_s']:.2f}s {timing['rss_KiB']/1024:.1f} MiB",
              f"s33={result['stress'][2]:.9f} MPa", flush=True)
        return read(path)
