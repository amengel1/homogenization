"""Reconstruct fields, then moments. Export portable numerical review tables."""
from collections import defaultdict
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import TRI, distributions, neighborhoods, pack
from host import digest, identity, read
from model import (BASIS, Cell, DIRECTIONS, E_NAMES, LABELS, LOADS, PERMS, PERM_SEED,
                   S_NAMES, axial, config, constants, deck, point, population, rotate, stiffness, tensor)
from moments import TOL, check, quadrature, summarize, superpose
from reference import verify
from study import SETTINGS, REPEATS, case_path, schedule, selected, selections
from transfer import basis, compare, ortho, save


def metric_rows(source, cell, load, result):
    e, s = np.array(result["strain"]), np.array(result["stress"])
    n = DIRECTIONS.get(load, [0, 0, 1])
    _, p = axial(n)

    def sd(A):
        variance = p@A@p
        assert variance >= -1e-12*(s@s)*(p@p)
        return np.sqrt(max(variance, 0))

    def entry(stat):
        return sd(np.array(result["class"][stat]))

    row = dict(id=f"{source}-{cell.key}-{load}", method=source, family=cell.family,
               K=cell.K, r=cell.r, m=cell.m, perm=cell.perm, load=load,
               energy=result["energy"], **dict(zip(E_NAMES, e)), **dict(zip(S_NAMES, s)),
               sd=sd(np.array(result["cov"])), within=entry("within"), between=entry("between"))
    if load == "E33":
        row["C33_GPa"] = s[2]/e[2]/1000
    if load in DIRECTIONS:
        a = tensor(e, True)
        v = np.cross([0, 1, 0], n)
        row.update(E_GPa=(p@s)/(n@a@n)/1000, transverse_plane=v@a@v, transverse_y=a[1, 1])
    if "grain" in result:
        row["within_grain"] = sd(np.array(result["grain"]["within"]))
        row["between_grain"] = sd(np.array(result["grain"]["between"]))
    moment = dict(id=row["id"], **pack("raw", np.array(result["raw"])),
                  **pack("cov", np.array(result["cov"])))
    for tag in ("class", "grain"):
        if tag in result:
            for name in ("within", "between"):
                moment.update(pack(tag+"_"+name, np.array(result[tag][name])))
    return row, moment


def write_groups(writer, key, cell, result):
    for kind in ("class", "grain"):
        if kind not in result:
            continue
        data = result[kind]
        for i, label in enumerate(data["keys"]):
            cls = cell.classes()[label] if kind == "grain" else label
            writer.writerow([key, kind, label+1, cls+1, data["volume"][i], *data["mean"][i],
                             *np.asarray(data["raw"][i])[TRI], *np.asarray(data["cov"][i])[TRI]])


def section(cell, fields):
    pos, grain, _ = quadrature(cell)
    y = np.unique(pos[:, 1])[4*cell.m]
    take = pos[:, 1] == y
    assert take.sum() == (8*cell.m)**2
    return pd.DataFrame(dict(K=cell.K, r=cell.r, m=cell.m, load="T3", grain=grain[take]+1,
                             element=np.flatnonzero(take)//8+1, native_point=np.flatnonzero(take)%8,
                             x=pos[take, 0], y=y, z=pos[take, 2], s33=fields[take, 9]))


def reconstruct(root, cell, errors):
    maps, C = basis(root, cell, errors)
    assert all(np.array_equal(f[:, 0], maps[0][:, 0]) for f in maps)
    # Ordered (element, native point) and physical xyz independently checked on every solve.
    for name, n in DIRECTIONS.items():
        target = 100*axial(n)[0]
        e = np.linalg.solve(C, target)
        fields = superpose(maps, e)
        result = summarize(cell, e, fields, {})
        check(result["errors"], "target", result["stress"]-target, 100)
        if name == "T3" and cell.m == 4 and cell.perm == 0:
            compare(root, cell, name, fields, errors)
        yield name, result, C, fields


def elastic_bounds(cell, C):
    """Energy bounds for the volume average, using physical grain fractions."""
    R = cell.rotations()
    local = stiffness(constants(cell.K))
    grains = np.array([rotate(local, x) for x in R])[cell.classes()]
    voigt = grains.mean(axis=0)
    reuss = np.linalg.inv(np.linalg.inv(grains).mean(axis=0))
    symmetric = (C+C.T)/2
    margins = [np.linalg.eigvalsh(x).min() for x in (symmetric, voigt-symmetric, symmetric-reuss)]
    assert min(margins) >= -TOL*np.max(voigt) and margins[0] > 0
    return dict(min_eigenvalue=margins[0], voigt_minus_C=margins[1], C_minus_reuss=margins[2])


def inputs(out):
    for repeated, file in [(False, "orientations"), (True, "repeated")]:
        np.savetxt(out/(file+".csv"), population(repeated), delimiter=",",
                   header=",".join(point.columns), comments="")
    pd.DataFrame(PERMS+1, columns=[f"g{j+1}" for j in range(64)]).to_csv(
        out/"assignments.csv", index_label="perm")
    save(out/"inputs.json", dict(texture_seed=2021, permutation_seed=PERM_SEED,
         mapping="Entry for grain g is 1-based orientation index. For repeated, map 1..32,33..51,52..64 to 1,2,3.",
         generator="NumPy default_rng, point.random_grains, then independent permutation stream",
         axes="1:1:r in sample frame", engineering_fields="E1 E2 E3 nu12 nu13 nu23 G12 G13 G23",
         engineering={K:constants(K) for K in (298, 773)},
         C_MPa={K:stiffness(constants(K)) for K in (298, 773)}, loads=LOADS, tensile=DIRECTIONS,
         m_counts=REPEATS, checks=dict(scaled=TOL, psd=1.e-12)))
    for m in (2, 4, 8):
        cell = Cell("ti", m, 298)
        _, _, conn, grain, _ = cell.mesh()
        with gzip.open(out/f"mesh-m{m}.csv.gz", "wt") as f:
            np.savetxt(f, np.column_stack([np.arange(len(conn)), grain, conn])+1, delimiter=",",
                       fmt="%d", comments="", header="element,grain,n1,n2,n3,n4,n5,n6,n7,n8")
    decks = out/"decks"
    decks.mkdir(exist_ok=True)
    for K, r in SETTINGS:
        cell = Cell("ti", 4, K, r)
        (decks/f"{cell.key}-E33.inp").write_text(deck(cell, LOADS["E33"]))
        (decks/"job.toml").write_text(config(cell))


def reduce_study(root):
    root = Path(root)
    out = root/"data"
    out.mkdir(exist_ok=True)
    assert identity() == read(root/"identity.json"), "Changed dependencies or solver inputs"
    reference, hcp_checks = verify()
    inputs(out)
    shared = [ortho(root, out, homogeneous) for homogeneous in (False, True)]
    assert not any(m["incomplete"] for m in shared)
    ids = selected(root)
    planned = list(dict.fromkeys([*schedule(), *selections(ids)]))
    audit, score, moment, stiffnesses, timing, slices, checks = [], [], [], [], [], [], []
    actual = set(p.name for p in (root/"cases").glob("*.json.gz"))
    assert actual == {case_path(root, c, n).name for c, n in planned}
    failed = sorted(p.name for p in (root/"attempts").iterdir())
    interrupted = [read(p) for p in sorted((root/"interrupted").glob("*/request.json"))]
    sample = defaultdict(list)
    bounds = []

    with gzip.open(out/"groups.csv.gz", "wt", newline="", compresslevel=5) as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "kind", "index", "orientation", "fraction", *S_NAMES,
                         *pack("raw", np.eye(6)), *pack("cov", np.eye(6))])

        def record(source, cell, name, result):
            row, m = metric_rows(source, cell, name, result)
            key = row["id"]
            checks.append(dict(id=key, **result["errors"]))
            score.append(row)
            moment.append(m)
            write_groups(writer, key, cell, result)
            return key

        def tangent_rows(cell, source, C):
            bounds.append(dict(cell=cell.key, method=source, **elastic_bounds(cell, C)))
            for j, case in enumerate(BASIS):
                stiffnesses.append(dict(cell=cell.key, method=source, column=case,
                                        **dict(zip(LABELS, C[:, j]))))

        for cell, name in planned:
            path = case_path(root, cell, name)
            a = read(path)
            inp = a["input"]
            e = np.array(inp["requested"])
            assert hashlib.sha256(deck(cell, e).encode()).hexdigest() == inp["deck"]
            assert hashlib.sha256(config(cell).encode()).hexdigest() == inp["config"]
            if name in LOADS:
                np.testing.assert_array_equal(e, LOADS[name])
            if a["field_hash"]:
                assert digest(root/"fields"/f"{cell.key}-{name}.npy") == a["field_hash"]
            key = record("FE", cell, name, a)
            audit.append(dict(id=key, input=inp, outputs=a["outputs"], reduction=digest(path),
                              field_hash=a["field_hash"], backend=a["backend"], flags=a["timing"]["command"]))
            timing.append(dict(id=key, elements=len(cell.mesh()[2]), backend=a["backend"]["name"],
                               package=a["backend"].get("factor_package", "dense_pivot"),
                               admitted=True, free_residual_N=a["free_residual_N"],
                               free_dofs=a["resources"]["free_dofs"],
                               **{k:v for k,v in a["timing"].items() if k != "command"}))
            if name == "E33" and cell.family in ("ti", "classes") and cell.m == 4:
                g = a["grain"]
                sample[cell.family, cell.K, cell.r].append(
                    (np.full(64, cell.perm), cell.classes(), g["volume"], g["mean"], g["raw"], g["cov"]))
        for (family, K, r, load), a in reference.items():
            cell = Cell(family, 0, K, r)
            record("HCP", cell, load, a)
            if load == "E33":
                tangent_rows(cell, "HCP", a["C"])
        for cell, name in planned:
            if cell.family != "ti" or name != "MIX":
                continue
            errors = {}
            for load, result, C, fields in reconstruct(root, cell, errors):
                record("reconstructed", cell, load, result)
                if load == "T3":
                    tangent_rows(cell, "FE", C)
                    if not cell.perm:
                        slices.append(section(cell, fields))
            checks.append(dict(id=cell.key, **errors))
    for request in interrupted:
        assert request in [a["input"] for a in audit], "Interrupted request not recovered"
    scores = pd.DataFrame(score)
    assert scores.id.is_unique
    for K, r in SETTINGS:
        a = scores.query("method == 'FE' and family == 'ti' and load == 'E33' and K == @K and r == @r")
        for m, n in REPEATS.items():
            assert sorted(a[a.m == m].perm) == list(range(n))
    nested = {}
    neighborhoods(sample, reference, nested).to_csv(out/"neighborhoods.csv.gz", index=False)
    distributions(scores).to_csv(out/"distributions.csv", index=False)
    scores.to_csv(out/"responses.csv", index=False)
    pd.DataFrame(moment).to_csv(out/"moments.csv.gz", index=False)
    pd.DataFrame(bounds).to_csv(out/"bounds.csv", index=False)
    pd.DataFrame(stiffnesses).to_csv(out/"tangents.csv", index=False)
    pd.DataFrame(timing).to_csv(out/"timing.csv", index=False)
    pd.concat(slices).to_csv(out/"sections.csv.gz", index=False)
    for branch in shared:
        for m, item in branch["meshes"].items():
            checks.append(dict(id=f"ortho-homogeneous-{branch['homogeneous']}-m{m}", **item["checks"]))
    checks.append(dict(id="neighborhoods", **nested))
    residuals = pd.DataFrame(checks).set_index("id")
    residuals.to_csv(out/"checks.csv")
    worst = {k:dict(value=v.max(), case=v.idxmax()) for k, v in residuals.items()}
    save(out/"summary.json", dict(planned=len(planned), completed=len(actual), selected=ids,
                                  incomplete_attempts=failed, recovered=interrupted, worst=worst, reference=hcp_checks))
    save(out/"provenance.json", read(root/"provenance.json") if (root/"provenance.json").exists() else {})
    save(out/"identity.json", read(root/"identity.json"))
    with gzip.open(out/"cases.json.gz", "wt") as f:
        import json
        json.dump(audit, f)
    save(out/"hashes.json", {str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*"))
                              if p.is_file() and p.name != "hashes.json"})
    print(f"Verified {len(actual)} native cases and {len(scores)} total responses.")
