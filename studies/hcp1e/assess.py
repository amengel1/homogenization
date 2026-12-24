"""Offline paired audit from HCP1D-format cross-load witnesses and case records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

import oracle
from readback import (BASIS, BC, DIRECT, TARGET, case_checks, cross_moments,
                      digest, inputs, moments, near, read, snapshot, stiffness)

METRICS = ["E3_GPa", "mean_MPa", "sd_MPa", "between_MPa2", "within_MPa2"]


def jobs():
    for m, n in [(2, 3), (4, 11)]:
        for p in range(n):
            for r in (.2, 1.):
                yield m, p, r


def required():
    names = set()
    for m, p, r in jobs():
        key = f"ti-773-r{r:g}-m{m}-p{p:02}"
        names.add(key+".pair.json.gz")
        for bc in BC:
            names.update(f"{key}-{bc}-{k}.json.gz" for k in DIRECT)
    return names


def complete(names):
    need = required()
    if set(names) != need:
        raise ValueError(f"Case mismatch: missing {need-set(names)}, extra {set(names)-need}")


def request(x, cell, bc, load, identity):
    expected = dict(cell=cell, bc=bc, load=load, imposed=DIRECT[load].tolist(), identity=identity)
    if x != expected:
        raise ValueError(f"Unexpected direct load {x}, expected {expected}")


def metrics(x):
    near(x["stress"], TARGET["T3"])
    within, between = (x["class"][j][2][2] for j in ("within", "between"))
    near(within+between, x["cov"][2][2])
    return np.array([.1/x["strain"][2], x["stress"][2], np.sqrt(x["cov"][2][2]),
                     between, within])


def controls(root, crystals):
    result = {}
    for key, x in read(root/"reference.json").items():
        stiffness(np.array(x["C"]), crystals)
        near(np.array(x["C"])@x["strain"], TARGET["T3"])
        z = x["class"]
        near(z["volume"], 1/64, 1e-12)
        actual = moments(crystals, np.array(z["mean"]), np.array(z["cov"]), x["strain"])
        for name, value in actual.items():
            near((z if name in ("within", "between") else x)[name], value)
        result[float(key)] = metrics(x)
    assert set(result) == {.2, 1.} and len(result) == 2
    return result


def physical_moments(path, cases, C):
    # HCP1D cross-load witnesses follow physical grain order. Its original
    # P00-only audit could index those rows by orientation. For permutations,
    # use grain rows after snapshot has checked them against the class map.
    grains = {name: {"class": x["grain"]} for name, x in cases.items()}
    cross_moments(path, grains, C)


def anchors(root):
    """A fresh run can proceed without an independent historical baseline."""
    directory = root/"history"
    if not directory.exists():
        print("Historical P00 comparison unassessed (no history directory)")
        return
    for r in (.2, 1.):
        name = f"ti-773-r{r:g}-m4-p00.pair.json.gz"
        current = read(root/"cases"/name)
        historical = read(directory/name)
        for bc in BC:
            near(current[bc]["C"], historical[bc]["C"], 1e-6)
            for k, tol in (("strain", 1e-12), ("cov", 1e-8)):
                near(current[bc]["tensile"]["T3"][k], historical[bc]["tensile"]["T3"][k], tol)
    print("Both historical P00 pairs checked")


def replay(root):
    complete(p.name for p in (root/"cases").iterdir())
    anchors(root)
    maps, crystals = inputs(root)
    reference = controls(root, crystals[773])
    witness = read(root/"witness/witness.json")
    signature = digest(root/"identity.json")
    checks, rows, matrices = [], [], []
    configs, commands, files = set(), set(), set()
    for m, p, r in jobs():
        cell = dict(family="ti", K=773, r=r, m=m, perm=p)
        key = f"ti-773-r{r:g}-m{m}-p{p:02}"
        pair = read(root/"cases"/(key+".pair.json.gz"))
        assert set(pair) == set(BC)
        energies = {}
        for bc in BC:
            tag = key+"-"+bc
            direct = {}
            for k, strain in DIRECT.items():
                label = tag+"-"+k
                x = direct[k] = read(root/"cases"/(label+".json.gz"))
                request(x["requested"], cell, bc, k, signature)
                configs.add(x["files"]["job.toml"])
                commands.add(tuple(x["timing"]["cmd"]))
                checks.append(case_checks(x, "ti", m, bc))
                snapshot(x, crystals[773], strain, maps[p])
                w = witness.pop(label)
                assert w["field"] == x["field_digest"] and w["stations"] == 512*m**3
                near([w["sum"], w["weight"]*w["stations"]], [1., 1.], 1e-12)
                if k == "MIX":
                    assert 0 <= w["independent_max_MPa"] <= 2e-7
            energies[bc] = np.array([x["energy"] for x in direct.values()])
            C = 1000*np.column_stack([direct[k]["stress"] for k in BASIS])
            z = pair[bc]
            near(C, z["C"], 1e-6)
            stiffness(C, crystals[773])
            assert set(z["errors"]) == {"symmetry", "mixed_strain", "mixed_stress",
                                        "T1_target", "T2_target", "T3_target"}
            assert all(0 <= v <= 2e-9 for v in z["errors"].values())
            near(C@DIRECT["MIX"], direct["MIX"]["stress"])
            files.add(tag+".npz")
            assert set(z["tensile"]) == set(TARGET)
            for k, target in TARGET.items():
                x = z["tensile"][k]
                snapshot(x, crystals[773], np.linalg.solve(C, target), maps[p])
                near(x["stress"], target)
            physical_moments(root/"witness"/(tag+".npz"), direct | z["tensile"], C)
            x = z["tensile"]["T3"]
            if p == 0 and m == 2 and r == .2:
                independent = oracle.solve(read(root/"selection.json"), bc)
                near(C, independent["C"], 1e-6)
                near(x["cov"], independent["covariance"], 1e-8)
            a = metrics(x)
            rows.append([m, p, r, bc, *a, *(a-reference[r])])
            matrices.append([m, p, r, bc, *C.flat, *x["strain"], *x["stress"],
                             np.linalg.eigvalsh((C+C.T)/2).min(), abs(C-C.T).max(),
                             z["errors"]["mixed_strain"], z["errors"]["mixed_stress"]])
        assert np.all(energies["periodic"] <= energies["affine"]*(1+2e-9))
        gap = np.subtract(pair["affine"]["C"], pair["periodic"]["C"])
        assert np.linalg.eigvalsh((gap+gap.T)/2).min() >= -1e-6
    assert len(configs) == len(commands) == 1 and not witness
    assert files == {path.name for path in (root/"witness").glob("*.npz")}
    return reference, rows, matrices, checks


def summaries(table):
    """One row per paired map, then one summary per contrast and metric."""
    result = []
    for name, group in table.groupby(["contrast", "series"]):
        assert sorted(group.perm) == list(range(11))
        random = group[group.perm != 0]
        anchor = group[group.perm == 0].iloc[0]
        for metric in METRICS:
            values = random[metric].to_numpy()
            center, spread = values.mean(), values.std(ddof=1)
            half = t.ppf(.975, 9)*spread/np.sqrt(10)
            result.append([*name, metric, center, spread, center-half, center+half,
                           values.min(), values.max(), int((values > 0).sum()),
                           anchor[metric], int((values < anchor[metric]).sum())])
    return pd.DataFrame(result, columns=["contrast", "series", "metric", "mean", "sample_sd",
                                        "low95", "high95", "min", "max", "positive",
                                        "P00", "below_P00"])


def tables(ref, rows, matrices, checks):
    keys = ["m", "perm", "r", "bc"]
    gap = ["gap_"+k for k in METRICS]
    scores = pd.DataFrame(rows, columns=keys+METRICS+gap)
    x = scores.set_index(keys)
    joint = []
    for p in range(11):
        shape = {}
        for r in (.2, 1.):
            tag = "flat" if r == .2 else "equiaxed"
            shape[r] = {}
            for bc in BC:
                a = x.loc[(4, p, r, bc)]
                shape[r][bc] = a[METRICS].to_numpy()
                joint.append([tag, bc, p, *shape[r][bc]])
                joint.append([tag, bc+"_gap", p, *a[gap]])
            shape[r]["change"] = shape[r]["periodic"]-shape[r]["affine"]
            joint.append([tag, "change", p, *shape[r]["change"]])
        for k in (*BC, "change"):
            joint.append(["flat_minus_equiaxed", k, p, *(shape[.2][k]-shape[1.][k])])
    pairs = pd.DataFrame(joint, columns=["contrast", "series", "perm", *METRICS])
    names = "11 22 33 12 13 23".split()
    fields = [f"C{i}_{j}_MPa" for i in names for j in names]
    fields += [label+i for label in ("strain", "stress_MPa") for i in names]
    fields += ["smallest_MPa", "skew_MPa", "MIX_strain_error", "MIX_stress_error"]
    return dict(responses=scores, paired=pairs, summary=summaries(pairs),
                reference=pd.DataFrame([[r, *a] for r, a in ref.items()], columns=["r", *METRICS]),
                stiffness=pd.DataFrame(matrices, columns=keys+fields), checks=pd.DataFrame(checks))


def main():
    if not __debug__:
        raise RuntimeError("Python assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = args.root/"data"
    if args.write:
        data.mkdir()
    for name, table in tables(*replay(args.root)).items():
        path = data/(name+".csv")
        if args.write:
            table.to_csv(path, index=False)
        actual = pd.read_csv(path, float_precision="round_trip")
        pd.testing.assert_frame_equal(actual, table, atol=1e-14, rtol=1e-11, check_dtype=False)
        print(name, len(table))


if __name__ == "__main__":
    main()
