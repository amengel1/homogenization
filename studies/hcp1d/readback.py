"""Offline HCP1D scientific audit. No study imports or executable dependencies.

Usage: python -B readback.py PACKET
Check SHA256SUMS first. The witness stores conditional cross-load moments,
not the original station arrays. HCP checks here use archived moments and
independent rotated single-crystal compliance, without re-solving HCP1A.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import t

BC = ("affine", "periodic")
CONDITIONS = [(773, .2), (773, 1.), (298, .2), (298, 1.)]
LABELS = "11 22 33 12 13 23".split()
STRESS = ["s"+k for k in LABELS]
STRAIN = "e11 e22 e33 g12 g13 g23".split()
BASIS = [k.upper() for k in STRAIN]
DIRECT = dict(zip(BASIS, np.eye(6)*.001))
DIRECT["MIX"] = np.array([6., -3., 2., 4., -5., 7.])/1.e4
TARGET = dict(zip(("T1", "T2", "T3"), 100.*np.eye(6)[:3]))
KEY = ["K", "r", "m", "perm", "load"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def near(x, y, atol=2.e-8, rtol=1.e-9):
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)


def matrix(row, name):
    values = row[[name+i+"_"+j for i in LABELS for j in LABELS]].to_numpy(float)
    return values.reshape(*values.shape[:-1], 6, 6)


def indexed(data, keys):
    x = data.set_index(keys)
    assert x.index.is_unique
    return x


def compare(actual, keys, records):
    """Require all keys, all columns, and the same pattern of blanks."""
    expected = indexed(pd.DataFrame(records), keys).sort_index()
    x = indexed(actual, keys).sort_index()
    assert x.index.equals(expected.index), x.index.symmetric_difference(expected.index)
    assert set(x.columns) == set(expected.columns), set(x.columns)^set(expected.columns)
    for name in x.columns:
        left, right = x[name].to_numpy(float), expected[name].to_numpy(float)
        assert np.array_equal(np.isnan(left), np.isnan(right)), name
        take = ~np.isnan(right)
        near(left[take], right[take], 1.e-14, 2.e-11)


def rotate(C, rotations):
    """Push forward with the true-stress transformation and its work dual."""
    a, b = np.array([(int(i)-1, int(j)-1) for i, j in LABELS]).T
    basis = np.zeros((6, 3, 3))
    basis[:, a, b] = basis[:, b, a] = np.eye(6)
    R = rotations[:, None]
    T = (R @ basis @ R.swapaxes(-1, -2))[:, :, a, b].transpose(0, 2, 1)
    return T @ C @ T.transpose(0, 2, 1)


def inputs(root):
    p, ident = read(root/"selection.json"), read(root/"identity.json")
    for item, sha in p["hashes"].items():
        assert digest(root/"provenance"/item) == sha
    for item, sha in ident["study"].items():
        assert digest(root/"source"/item) == sha
    labels = np.loadtxt(root/"provenance/assignments.csv", delimiter=",", skiprows=1, dtype=int)
    np.testing.assert_array_equal(labels[:, 0], np.arange(100))
    np.testing.assert_array_equal(np.loadtxt(root/"provenance/orientations.csv", delimiter=",", skiprows=1),
                                  p["texture"])
    assert ident["manifest"] == digest(root/"selection.json")
    assert ident["profiles"]["serial_petsc"] and ident["profiles"]["build"] == "Release"
    assert p["protocol"] == "HCP1D" and list(map(tuple, p["conditions_K_r"])) == CONDITIONS
    assert p["meshes"] == [2, 4, 8] and tuple(p["bc"]) == BC
    assert p["direct_loads"] == {k: v.tolist() for k, v in DIRECT.items()}
    np.testing.assert_array_equal(p["reconstruction_MPa"], list(TARGET.values()))
    rng = np.random.default_rng(20261223)
    maps = np.array([np.arange(64)]+[rng.permutation(64) for _ in range(10)])
    assert p["map_by_grain_1_based"] == {f"P{i:02}": (a+1).tolist() for i, a in enumerate(maps)}
    np.testing.assert_array_equal(labels[:11, 1:], maps + 1)
    q = np.random.default_rng(2021).standard_normal((64, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    near(p["texture"], np.column_stack((np.full(64, 1/64), q)), 1.e-15, 0.)
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    crystals = {}
    for K, row in [(298, [162.4, 92., 69., 180.7, 35.2, 46.7]),
                   (773, [136.8, 98.6, 68.8, 162.7, 19.1, 37.])]:
        a, b, c, d, f, g = np.array(row)*1000.
        C = np.diag([a, a, d, f, g, g])
        C[0, 1] = C[1, 0] = b
        C[0:2, 2] = C[2, 0:2] = c
        S = np.linalg.inv(C)
        near(ident["constants"][str(K)], [*list(1/S.diagonal()[:3]),
             -S[0, 1]/S[0, 0], -S[0, 2]/S[0, 0], -S[1, 2]/S[1, 1], f, g, g], 1.e-12)
        crystals[K] = rotate(C, R)
    # ORTHO-8-v1 is transversely isotropic. Only the rotated c direction matters.
    axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1],
                     [1, -1, 2], [2, 1, -1], [-1, 2, 1], [1, 2, 3]], float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    R = Rotation.from_quat(np.column_stack((-axes[:, 1], axes[:, 0], np.zeros(8), 1+axes[:, 2])))
    S = np.diag(1/np.array([100000., 100000., 150000., 40000., 48000., 48000.]))
    S[0, 1] = S[1, 0] = -.25/100000.
    S[:2, 2] = S[2, :2] = -.2/100000.
    crystals["ortho"] = rotate(np.linalg.inv(S), R.as_matrix())
    crystals["homogeneous"] = crystals["ortho"][[3]]
    if (root/"data/hcp_checks.json").is_file():
        controls = read(root/"data/hcp_checks.json")
        for key, value in controls.items():
            if not key.startswith("uniform_"):
                assert 0 <= value <= 2.e-9, key
        for key, value in {"298_1": 114.701405, "298_0.2": 115.154047,
                           "773_1": 82.089577, "773_0.2": 83.474861}.items():
            near(controls["uniform_"+key+"_GPa"], value, 5.1e-7, 0.)
    return maps, crystals


def moments(C, u, v, e):
    """Equal physical fractions. Check mean strain and energy using local compliance."""
    assert u.shape == (len(C), 6) and v.shape == C.shape
    near(v, v.transpose(0, 2, 1))
    assert np.linalg.eigvalsh(v).min() >= -5.e-8
    compliance = np.linalg.inv(C)
    near(np.einsum("ijk,ik->ij", compliance, u).mean(0), e, 1.e-12)
    raw = v + u[:, :, None]*u[:, None, :]
    energy = np.einsum("ijk,ijk->", compliance, raw)/(2*len(C))
    s = u.mean(0)
    near(energy, .5*s@e, 1.e-11)
    within = v.mean(0)
    between = (u-s).T@(u-s)/len(u)
    return dict(stress=s, energy=energy, within=within, between=between,
                raw=raw.mean(0), cov=within+between)


def snapshot(x, C, e, order):
    near(x["volume"], 1., 1.e-12, 0.)
    near(x["strain"], e, 1.e-12)
    near(x["mean_strain"], e, 1.e-12)
    group = x["class"]
    result = moments(C, np.array(group["mean"]), np.array(group["cov"]), e)
    for key, value in result.items():
        near((group if key in ("within", "between") else x)[key], value,
             1.e-11 if key == "energy" else 2.e-8)
    np.testing.assert_array_equal(group["keys"], np.unique(order))
    np.testing.assert_array_equal(x["grain"]["keys"], np.arange(len(order)))
    for item in (group, x["grain"]):
        mu = np.array(item["mean"])
        near(item["volume"], 1/len(mu), 1.e-12, 0.)
        near(item["raw"], np.array(item["cov"])+mu[:, :, None]*mu[:, None, :])
    if len(order) == len(C):
        for key in ("mean", "cov"):
            near(x["grain"][key], np.array(group[key])[order])
    else:
        near(x["grain"]["mean"], np.tile(C[0]@e, (8, 1)))
        near(x["cov"], 0.)
    assert all(0 <= error <= 2.e-9 for error in x["errors"].values())


def case_checks(x, family, m, bc):
    back = x["backend"]
    assert back["name"] == "petsc" and back["method"] == "direct_lu"
    assert back["factor_package"] == "mumps" and back["mpi_ranks"] == 1
    t0, state = x["timing"], x["endpoint"]
    assert t0["returncode"] == 0 and min(t0[k] for k in ("wall_s", "rss_KiB", "bytes")) > 0
    assert state["attempts"] == state["step"] == state["increment"] == state["total_time"] == 1
    eq = state["convergence"]["engineering_equilibrium"]
    assert eq["phase"] == "fresh_final" and eq["reference_force"] == 1.
    assert eq["absolute_force_tolerance"] == 1.e-11 and eq["relative_force_tolerance"] == 1.e-10
    assert eq["displacement_correction_norm"] <= eq["maximum_displacement_correction"] == 1.e-12
    assert x["free_residual_N"] == state["free_residual"] <= state["convergence"]["threshold"]
    n = m*(4 if family == "ti" else 2)
    assert x["resources"]["active_dofs"] == 3*(n+1)**3
    assert x["equations"] == (0 if bc == "affine" else 3*((n+1)**3-n**3-3))
    assert x["reduced_dofs"] == 3*((n-1)**3 if bc == "affine" else n**3-1)
    if bc == "periodic":
        for key in ("class_force_N", "control_force_N", "force_recovery_N", "jump_mm", "equation_mm"):
            assert 0 <= x["periodic"][key] <= (1.e-9 if key.endswith("_N") else 1.e-12)
    stats = x["performance"]["petsc"]
    assert stats["successful_solves"] == stats["solves"] > 0
    near(stats["fill_ratio"], stats["factor_nonzeros"]/stats["nonzeros"], 1.e-12)
    return dict(**x["requested"]["cell"], bc=bc, load=x["requested"]["load"],
                **{k: val for k, val in t0.items() if k != "cmd"}, free_N=x["free_residual_N"],
                **x["errors"], **x.get("periodic", {}))


def stiffness(C, crystals):
    near(C, C.T, 1.e-6)
    eig = np.linalg.eigvalsh
    symmetric = (C+C.T)/2
    assert eig(symmetric)[0] > 0
    assert eig(crystals.mean(0)-symmetric)[0] >= -1.e-6
    assert eig(symmetric-np.linalg.inv(np.linalg.inv(crystals).mean(0)))[0] >= -1.e-6


def cross_moments(file, cases, C):
    """Contract the 36 x 36 conditional covariance at each loading, including MIX."""
    with np.load(file, allow_pickle=False) as src:
        U, V = src["mean"], src["cov"]
    assert U.shape == (64, 36) and V.shape == (64, 36, 36)
    near(V, V.transpose(0, 2, 1))
    assert np.linalg.eigvalsh(V).min() >= -1.e-8
    near(U.mean(0).reshape(6, 6)*1.e3, C, 1.e-6)
    for name, x in cases.items():
        coeff = np.linalg.inv(C)@TARGET[name] if name in TARGET else DIRECT[name]
        transform = np.kron(np.eye(6), coeff*1.e3)
        near(U@transform.T, x["class"]["mean"])
        near(transform@V@transform.T, x["class"]["cov"])


def inventory(root, timing, crystals, maps):
    """Enumerate every planned job, including missing fine jobs, before consulting the tables."""
    identity = digest(root/"identity.json")
    witness = read(root/"witness/witness.json")
    oracle = read(root/"oracle.json")
    seen, arrays, jobs, commands, configs = set(), set(), set(), set(), set()
    times, scores, stiffnesses, missing = [], {}, {}, []
    cells = [("homogeneous", 0, 1., 1, 0), ("ortho", 0, 1., 1, 0)]
    cells += [("ti", k, r, m, 0) for k, r in CONDITIONS for m in (2, 4, 8)]
    cells += [("ti", k, r, 4, p) for k, r in CONDITIONS for p in range(1, 11)]
    for family, k, r, m, p in cells:
        cell = dict(family=family, K=k, r=r, m=m, perm=p)
        stem = f"{family}-{k}-r{r:g}-m{m}-p{p:02}"
        pair = root/"cases"/(stem+".pair.json.gz")
        complete = pair.is_file()
        assert complete == (p == 0) or (m == 8 and not complete), stem
        if complete:
            seen.add(pair.name)
            data = read(pair)
            assert set(data) == set(BC)
        order = maps[p] if k else (np.arange(8) if family == "ortho" else np.full(8, 3))
        moduli = crystals[k or family]
        direct = {}
        for bc in BC:
            tag = stem+"-"+bc
            direct[bc] = {}
            for load in (["E33"] if p else DIRECT):
                name = tag+"-"+load
                path = root/"cases"/(name+".json.gz")
                if not path.is_file() and m == 8 and not complete:
                    missing.append(name)
                    continue
                x = read(path)
                seen.add(path.name)
                assert x["requested"] == dict(cell=cell, bc=bc, load=load,
                                               imposed=DIRECT[load].tolist(), identity=identity)
                commands.add(tuple(x["timing"]["cmd"]))
                configs.add(x["files"]["job.toml"])
                times.append(case_checks(x, family, m, bc))
                snapshot(x, moduli, DIRECT[load], order)
                direct[bc][load] = x
                if k:
                    w = witness[name]
                    jobs.add(name)
                    assert w["field"] == x["field_digest"] and w["stations"] == 512*m**3
                    near([w["sum"], w["weight"]*w["stations"]], [1., 1.], 1.e-12, 0.)
                    if load == "MIX" and complete:
                        assert 0 <= w["independent_max_MPa"] <= 2.e-7
                    if p or complete:
                        scores[k, r, m, p, load, bc] = x
            if not complete:
                continue
            z = data[bc]
            C = 1000.*np.column_stack([direct[bc][key]["stress"] for key in BASIS])
            near(z["C"], C, 1.e-6)
            stiffness(C, moduli)
            near(z["smallest"], np.linalg.eigvalsh((C+C.T)/2)[0])
            assert max(z["errors"].values()) <= 2.e-9
            near(C@DIRECT["MIX"], direct[bc]["MIX"]["stress"])
            assert set(z["tensile"]) == set(TARGET)
            for load, target in TARGET.items():
                x = z["tensile"][load]
                snapshot(x, moduli, np.linalg.inv(C)@target, order)
                near(x["stress"], target)
                if k:
                    scores[k, r, m, p, load, bc] = x
            if k:
                stiffnesses[k, r, m, bc] = z
                arrays.add(tag+".npz")
                cross_moments(root/"witness"/(tag+".npz"), direct[bc] | z["tensile"], C)
            if (k, r, m) == (773, .2, 2):
                x = z["tensile"]["T3"]
                near(oracle[bc]["C"], C, 1.e-6)
                near(oracle[bc]["covariance"], x["cov"])
                near(oracle[bc]["E_GPa"], .1/x["strain"][2])
                near(oracle[bc]["SD_MPa"], np.sqrt(x["cov"][2][2]))
        for load in direct["affine"].keys() & direct["periodic"].keys():
            assert direct["periodic"][load]["energy"] <= direct["affine"][load]["energy"]*(1+2.e-9)
        if complete:
            D = np.subtract(data["affine"]["C"], data["periodic"]["C"])
            assert np.linalg.eigvalsh((D+D.T)/2)[0] >= -1.e-6
    assert seen == {f.name for f in (root/"cases").glob("*.json.gz")}
    assert jobs == set(witness) and arrays == {f.name for f in (root/"witness").glob("*.npz")}
    assert len(commands) == len(configs) == 1
    compare(timing, ["family", *KEY, "bc"], times)
    print(f"{len(times)} direct cases, {len(arrays)//2} Ti stiffness pairs, {len(missing)} missing fine solves")
    if missing:
        print("Missing fine jobs", *missing)
    return scores, stiffnesses


def responses(scores, groups, matrices, jobs, stiffnesses, maps, crystals):
    idx = KEY+["bc"]
    scores = indexed(scores, idx).sort_index()
    expected = {(k, r, 0, 0, name, "HCP") for k, r in CONDITIONS for name in (*TARGET, "E33", "MIX")}
    assert set(scores.index) == expected | set(jobs)
    groups = indexed(groups, idx+["orientation"]).sort_index()
    assert set(groups.index.droplevel(-1)) == set(scores.index)
    matrices = indexed(matrices, ["K", "r", "m", "bc"]).sort_index()
    assert set(matrices.index) == set(stiffnesses) | {(k, r, 0, "HCP") for k, r in CONDITIONS}
    for key, row in matrices.iterrows():
        C = matrix(row, "C")
        stiffness(C, crystals[key[0]])
        if key in stiffnesses:
            z = stiffnesses[key]
            near(C, z["C"], 1.e-6)
            near(row.minimum, z["smallest"])
            for name, val in z["errors"].items():
                near(row[name], val, 1.e-18)
    for key, row in scores.iterrows():
        k, r, m, p, name, bc = key
        block = groups.loc[key]
        np.testing.assert_array_equal(block.index.to_numpy(), np.arange(1, 65))
        near(block.fraction.to_numpy(), 1/64, 1.e-12, 0.)
        mu = block[STRESS].to_numpy()
        cov = matrix(block, "cov")
        s, e = row[STRESS].to_numpy(float), row[STRAIN].to_numpy(float)
        if m:
            x = jobs[key]
            np.testing.assert_array_equal(block.grain, np.argsort(maps[p])+1)
            near(mu, x["class"]["mean"])
            near(cov, x["class"]["cov"])
            near(s, x["stress"])
            near(e, x["strain"], 1.e-12)
            near(row.energy, x["energy"], 1.e-11)
        else:
            assert block.grain.isna().all()
        a = moments(crystals[k], mu, cov, e)
        near(s, a["stress"])
        near(row.energy, a["energy"], 1.e-11)
        axis = list(TARGET).index(name) if name in TARGET else 2
        for tag in ("cov", "raw", "within", "between"):
            near(matrix(row, tag), a[tag])
            if tag != "raw":
                near(row["sd" if tag == "cov" else tag], np.sqrt(max(0., a[tag][axis, axis])))
        if not p:
            C = matrix(matrices.loc[k, r, m, bc], "C")
            near(C@e, s)
        if name in TARGET:
            near(e, np.linalg.inv(C)@TARGET[name], 1.e-12)
            near(s, TARGET[name])
            near(row.E_GPa, .1/e[axis])
        else:
            near(e, DIRECT[name], 1.e-12)
            assert pd.isna(row.E_GPa)
        if m == 0 or name in TARGET:
            near(row.C33_GPa, C[2, 2]/1000)
        elif name == "E33":
            near(row.C33_GPa, s[2])
        else:
            assert pd.isna(row.C33_GPa)
    print(f"{len(scores)} responses, {len(groups)} orientation records, {len(matrices)} stiffness matrices")
    return scores, groups


def comparisons(scores, pairs, arrangements):
    records = []
    metrics = ["sd", "within", "between", "energy", "C33_GPa"]
    for key, a in scores.xs("affine", level="bc").iterrows():
        k, r, m, perm, load = key
        b = scores.loc[(*key, "periodic")]
        ref = (k, r, 0, 0, load, "HCP")
        record = dict(zip(KEY, key))
        for metric in metrics+["s33", "E_GPa"]:
            x, y = a[metric], b[metric]
            if pd.isna(x):
                assert pd.isna(y)
                continue
            for postfix, val in (("affine", x), ("periodic", y), ("delta", y-x),
                                 ("pct", (y-x)*100/x if abs(x)>1.e-9 else None)):
                record[metric+"_"+postfix] = val
            if ref in scores.index:
                z = scores.loc[ref, metric]
                record[metric+"_hcp"] = z
                for tag, value in (("a", x), ("p", y)):
                    record[f"{metric}_{tag}_gap_pct"] = 100*(value-z)/z if abs(z)>1.e-9 else None
        if load in DIRECT:
            assert b.energy <= a.energy*(1+2.e-9)
        records.append(record)
    compare(pairs, KEY, records)
    intervals = []
    for k, r in CONDITIONS:
        selected = pairs[(pairs.K == k) & (pairs.r == r) & (pairs.perm > 0)].sort_values("perm")
        np.testing.assert_array_equal(selected.perm, np.arange(1, 11))
        for metric in metrics:
            for kind in ("affine", "periodic", "delta", "pct"):
                y = selected[metric+"_"+kind].to_numpy()
                sd = np.sqrt(((y-y.mean())**2).sum()/9)
                se = sd/np.sqrt(10)
                intervals.append(dict(K=k, r=r, kind=kind, metric=metric, n=10, mean=y.mean(),
                                      low=y.min(), high=y.max(), sample_sd=sd, se=se,
                                      halfwidth95=t.isf(.025, 9)*se))
    compare(arrangements, ["K", "r", "kind", "metric"], intervals)
    print(f"{len(records)} paired comparisons, {len(intervals)} arrangement summaries")


def placement(groups, scores, table):
    table = indexed(table, ["K", "r", "bc"])
    assert set(table.index) == {(k, r, bc) for k, r in CONDITIONS for bc in BC}
    for (k, r, bc), row in table.iterrows():
        keys = [(k, r, 4, i, "E33", bc) for i in range(1, 11)]
        mu = np.stack([groups.loc[key][STRESS].to_numpy() for key in keys])
        total_mean = mu.mean(axis=(0, 1))
        near(row[STRESS].to_numpy(), total_mean)
        within = np.mean([matrix(groups.loc[key], "cov") for key in keys], axis=(0, 1))
        orientation = mu.mean(axis=0)-total_mean
        diff = mu-mu.mean(axis=0)
        variation = np.einsum("ijk,ijl->kl", diff, diff)/640
        macro = mu.mean(axis=1)-total_mean
        cell = np.mean([matrix(scores.loc[key], "cov") for key in keys], axis=0)
        total = np.mean([matrix(scores.loc[key], "raw") for key in keys], axis=0)
        total -= np.outer(total_mean, total_mean)
        for tag, value in (("within", within), ("placement", variation),
                           ("orientation", orientation.T@orientation/64), ("total", total),
                           ("macro", macro.T@macro/10), ("per_cell", cell)):
            near(matrix(row, tag), value)
        near(total, within + variation + orientation.T@orientation/64)
        near(total, cell + macro.T@macro/10)
    print(f"{len(table)} pooled decompositions excluding P00")


def read_table(path):
    # One lost bit in a stress can dominate a small periodic-minus-affine difference.
    return pd.read_csv(path, float_precision="round_trip")


def verify(root):
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    def csv(name):
        ext = ".csv.gz" if name == "conditional" else ".csv"
        return read_table(root/"data"/(name+ext))
    maps, crystals = inputs(root)
    jobs, matrices = inventory(root, csv("timing"), crystals, maps)
    scores, groups = responses(csv("responses"), csv("conditional"), csv("stiffness"),
                               jobs, matrices, maps, crystals)
    comparisons(scores, csv("pairs"), csv("arrangements"))
    placement(groups, scores, csv("placement"))
    print("HCP1D offline numerical readback passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
