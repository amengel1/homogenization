"""Independent readback checks on the portable review and representative raw frames."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_check(frame):
    """Direct scalar sums on CSV. No import of the campaign reducer."""
    def records(file):
        with (frame/file).open() as stream:
            yield from csv.DictReader(stream)

    weights, stress, energy = [], [], []
    ids = set()
    names = "11 22 33 12 13 23".split()
    for p in records("points.csv"):
        assert p["position"] == "integration_point" and p["increment"] == "1"
        ids.add((int(p["element_id"]), int(p["native_point"])))
        v = float(p["reference_weight"])
        weights.append(v)
        stress.append(float(p["S33"]))
        energy.append(.5*v*math.fsum(float(p["S"+k])*float(p["E"+k]) for k in names))
    assert len(ids) == len(weights)
    V = math.fsum(weights)
    mean = math.fsum(w*x for w, x in zip(weights, stress))/V
    sd = math.sqrt(math.fsum(w*(x-mean)**2 for w, x in zip(weights, stress))/V)
    W = math.fsum(energy)
    work, force = [], []
    for p in records("nodal.csv"):
        work.extend(.5*float(p["U"+j])*float(p["RF"+j]) for j in "123")
        force.append(float(p["RF3"])*float(p["Z"]))
    np.testing.assert_allclose([V, math.fsum(work), math.fsum(force)], [1., W, V*mean],
                               rtol=1e-11, atol=1e-12)
    return [mean, sd, W/V]


def verify(root, raw=None):
    assert __debug__
    data = root/"data"
    for path, expected in json.loads((data/"hashes.json").read_text()).items():
        assert sha(data/path) == expected, path
    scores = pd.read_csv(data/"responses.csv").set_index("id")
    time = pd.read_csv(data/"timing.csv").set_index("id")
    summary = json.loads((data/"summary.json").read_text())
    jobs = json.loads(gzip.decompress((data/"cases.json.gz").read_bytes()))
    assert len(time) == summary["completed"] == summary["planned"] == len(jobs)
    assert time.admitted.all() and not summary["incomplete_attempts"]
    assert {j["id"] for j in jobs} == set(time.index) == set(scores.query("method=='FE'").index)
    for j in jobs:
        if time.loc[j["id"],"elements"] > 8:
            assert j["backend"]["factor_package"] == "mumps" and j["backend"]["mpi_ranks"] == 1
    contract = data/"ORTHO-8-v1"
    for folder in (contract, contract/"homogeneous"):
        assert not json.loads((folder/"manifest.json").read_text())["incomplete"]
        a = pd.read_csv(folder/"cases.csv")
        g = pd.read_csv(folder/"grains.csv")
        assert len(a) == 21 and len(g) == 168
        assert not g.duplicated(["bc","m","case","grain"]).any()
        names = "s11 s22 s33 s12 s13 s23".split()
        for m, group in a.groupby("m"):
            C = np.loadtxt(folder/f"m{m}-C-MPa.csv", skiprows=1, delimiter=",")
            np.testing.assert_allclose(C, group[names].iloc[:6].values.T*1000, atol=1e-9)
            e = group["e11 e22 e33 g12 g13 g23".split()].iloc[-1].values
            np.testing.assert_allclose(C@e, group[names].iloc[-1].values, atol=1e-9)
            np.testing.assert_allclose(.5*e@C@e, group.energy_density_MPa.iloc[-1], rtol=1e-11)
    # Independently reconstruct every conditional and full axial variance.
    moments = pd.read_csv(data/"moments.csv.gz").set_index("id")
    groups = pd.read_csv(data/"groups.csv.gz")
    np.testing.assert_allclose(groups.raw_33_33-groups.s33**2, groups.cov_33_33, atol=2e-8, rtol=1e-10)
    for kind, a in groups.groupby("kind"):
        z = a.groupby("id").fraction.sum()
        np.testing.assert_allclose(z, 1, atol=2e-12, rtol=0.)
        mu = (a.s33*a.fraction).groupby(a.id).sum()
        np.testing.assert_allclose(mu, scores.loc[mu.index].s33, atol=1e-9, rtol=1e-11)
        v = (a.fraction*(a.cov_33_33+(a.s33-a.id.map(mu))**2)).groupby(a.id).sum()
        np.testing.assert_allclose(v, moments.loc[v.index].cov_33_33, atol=2e-8, rtol=1e-10)
    per = pd.read_csv(data/"assignments.csv", index_col=0)
    assert not per.duplicated().any()
    np.testing.assert_array_equal(np.sort(per.values), np.tile(np.arange(1,65),(100,1)))
    for row in scores[scores.load.isin(["T3","T1","T45"])].itertuples():
        var = moments.loc[row.Index]
        if row.load == "T3":
            E, V = .1/row.e33, var.cov_33_33
        elif row.load == "T1":
            E, V = .1/row.e11, var.cov_11_11
        else:
            E = .2/(row.e11+row.e33+row.g13)
            V = .25*(var.cov_11_11+var.cov_33_33+2*var.cov_11_33)
            V += var.cov_13_13+var.cov_11_13+var.cov_33_13
        np.testing.assert_allclose([E, V], [row.E_GPa,row.sd**2], rtol=2e-11)
    if raw:
        paths = sorted(raw.glob("*/out/step-1-increment-1"))
        assert paths
        for frame in paths:
            key = "FE-"+frame.parents[1].name.rsplit("-",1)[0]
            np.testing.assert_allclose(raw_check(frame), scores.loc[key,["s33","sd","energy"]].to_numpy(float),
                                       rtol=2e-11, atol=1e-10)
        print(f"Read back {len(paths)} retained accepted frames")
    if (root/"report/HCP1C-Report.pdf").exists():
        import pymupdf
        doc = pymupdf.open(root/"report/HCP1C-Report.pdf")
        assert len(doc) == 15
        text = " ".join(doc[0].get_text().split())
        assert f"{len(time)} native solves" in text
        for method,m in [("reconstructed",8),("HCP",0)]:
            a = scores.query("method==@method and m==@m and load=='T3' and perm==0")
            assert len(a) == 4
            for v in [*a.E_GPa, *a.sd]:
                assert f"{v:.3f}" in text
        for K in (298,773):
            fe = scores.query("method=='reconstructed' and load=='T3' and perm==0 and m==8 and K==@K")
            hcp = scores.query("method=='HCP' and load=='T3' and K==@K").set_index("r")
            for v in fe.itertuples():
                ref = hcp.loc[v.r]
                assert f"{100*(v.E_GPa/ref.E_GPa-1):+.2f}%" in text
                assert f"{100*(v.sd/ref.sd-1):+.1f}%" in text
            level = scores.query("family=='ti' and m==4 and load=='E33' and K==@K")
            pairs = level.pivot(index="perm",columns="r",values="sd")
            delta = pairs[1.] - pairs[.2]
            assert len(delta) == 100 and (delta > 0).all()
            assert f"{delta.mean():.2f} MPa" in text
        sample = scores.query("family=='ti' and K==298 and r==1 and m==4 and load=='E33'")
        assert len(sample) == 100
        for v in [sample.C33_GPa.min(),sample.C33_GPa.max()]:
            assert f"{v:.3f}" in text
        for v in [sample.sd.min(),sample.sd.max()]:
            assert f"{v:.2f}" in text
        print("All executive table values, ranges and case count matched the PDF")
    print(f"Verified {len(scores)} responses, {len(groups)} group rows and {len(jobs)} native jobs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    verify(args.root, args.raw)
