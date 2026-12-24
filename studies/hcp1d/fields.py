"""Matched single-ramp decks and checked HCP1C-format station readback.

Use the reviewed RVE1-ORTHO python/ and tools/ plus studies/hcp1c on PYTHONPATH.
The caller owns scheduling and executes case.inp with job.toml into out/.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from host import NATIVE, digest, fingerprint, read
from model import LABELS, constants, deck as affine_deck, tensor
from moments import check, quadrature, summarize
from nautilus import Orthotropic
from nautilus.analysis import JobSettings
from nautilus.constraints import ElasticMesh, _equations
from nautilus.periodic import periodic_plan


def _require_bc(bc):
    if bc not in ("affine", "periodic"):
        raise ValueError(f"Unknown boundary condition {bc}")


def config(cell, bc):
    """Identical controls, including engineering tolerances, in both jobs."""
    _require_bc(bc)
    # The optional local MPC tolerance is unavailable on oriented direct BCs.
    settings = JobSettings(backend="petsc", direct_mumps=True, reference_force=1.,
                           maximum_displacement_correction=1.e-12,
                           absolute_tolerance=1.e-11, relative_tolerance=1.e-10)
    return settings._toml((), False) + "[diagnostics]\nperformance = true\n"


@lru_cache(maxsize=1)
def _plan(cell):
    xyz, _, conn, gid, _ = cell.mesh()
    d = constants(cell.K)
    grains = [Orthotropic(f"G{i}", d[:3], d[3:6], d[6:], R[:, 0], R[:, 1])
              for i, R in enumerate(cell.rotations()[cell.classes()], 1)]
    mesh = ElasticMesh(dict(enumerate(xyz, 1)), dict(enumerate((conn+1).tolist(), 1)),
                       {i: grains[g] for i, g in enumerate(gid, 1)})
    plan = periodic_plan(mesh, 1, np.diag(xyz.max(axis=0)), tolerance=1.e-12)
    assert abs(plan.volume-1.) < 1.e-12
    return plan


def deck(cell, strain, bc):
    """Reuse the exact affine deck up through the physical model definition."""
    _require_bc(bc)
    source = affine_deck(cell, strain)
    if bc == "affine":
        return source
    model, step = source.split("*Step,")
    ramp, boundary = step.split("*Boundary\n")
    plan = _plan(cell)
    rows = []
    _equations(rows, plan.pairs)
    controls = {plan.gauge, *plan.controls}
    rows.append("*Step,"+ramp+"*Boundary")
    rows.extend(line for line in boundary.splitlines()[:-1]
                if int(line.partition(",")[0]) in controls)
    return model + "\n".join(rows + ["*End Step", ""])


def _geometry(cell, out, model):
    xyz, _, conn, gid, _ = cell.mesh()
    geo = read(out/"solid-model.json")
    assert geo["profile"] == "native_oriented_orthotropic_and_compatible_elastic"
    assert geo["strain"] == "infinitesimal_engineering_shear"
    assert geo["stress"] == "cauchy_true_shear" and geo["tensor_components"] == LABELS
    assert geo["geometry"] == "reference" and geo["axes"] == "global_cartesian"
    for i, (node, x) in enumerate(zip(geo["nodes"], xyz, strict=True), 1):
        assert node["node_id"] == node["source_label"] == i
        assert node["reference_xyz"] == x.tolist()
    for i, (el, nodes) in enumerate(zip(geo["elements"], conn+1, strict=True), 1):
        assert el["element_id"] == el["source_label"] == i
        assert el["connectivity"] == nodes.tolist() and el["formulation"] == NATIVE
    sections = zip(model["sections"], model["materials"],
                   cell.rotations()[cell.classes()], strict=True)
    for i, (s, law, R) in enumerate(sections, 1):
        assert s["id"] == s["material"] == law["id"] == i
        assert s["element_set"]["normalized"] == f"G{i}"
        assert s["elements"] == (np.flatnonzero(gid == i-1)+1).tolist()
        assert s["orientation"]["normalized"] == f"A{i}"
        assert law["name"]["normalized"] == f"M{i}" and law["law"] == "orthotropic_linear_elastic"
        assert law["young_moduli"] + law["poisson_ratios"] + law["shear_moduli"] == list(constants(cell.K))
        assert law["orientation_axis1"] == R[:, 0].tolist()
        assert law["orientation_plane12"] == R[:, 1].tolist()


def _receipt(cell, bc, path):
    """Discard large source spans before loading station tables."""
    out = path/"out"
    rec = read(out/"receipt.json")
    assert rec["status"] == rec["solver_status"] == rec["publication_status"] == "completed"
    assert rec["published_increments"] == rec["accepted_increments"] == 1
    assert rec["cutbacks"] == rec["retries"] == rec["failed_attempts"] == rec["rejected_attempts"] == 0
    assert rec["parallel_execution"]["effective_assembly_threads"] == 1
    assert rec["parallel_execution"]["effective_factorization_threads"] == 1
    assert rec["qualification"]["executed_equilibrium_policy"] == "engineering"
    profile = rec["qualification"]["admitted_profile"]
    key = "mpc-" if bc == "periodic" else ""
    assert profile["id"] == f"native-oriented-elastic-{key}c3d8-v1"
    assert profile["backend"] == "petsc_preonly_lu_mumps"
    assert rec["last_accepted"] == rec["last_published"]
    conv = rec["last_accepted"]["convergence"]
    eng = conv["engineering_equilibrium"]
    assert eng["phase"] == "fresh_final" and eng["reference_force"] == 1.
    assert eng["absolute_force_tolerance"] == 1.e-11 and eng["relative_force_tolerance"] == 1.e-10
    assert conv["fresh_correction_checked"] or rec["last_accepted"]["free_residual"] == 0.
    assert eng["displacement_correction_norm"] <= eng["maximum_displacement_correction"] == 1.e-12
    backend = rec["backend"]
    assert backend["name"] == "petsc" and backend["method"] == "direct_lu"
    assert backend["factor_package"] == "mumps" and backend["mpi_ranks"] == 1
    pre = rec["preflight"]
    assert pre["status"] == "static_admitted"
    assert sorted(a["sha256"] for a in pre["sources"]["documents"]) == sorted(
        digest(path/f) for f in ("case.inp", "job.toml"))
    model = pre["model"]
    _geometry(cell, out, model)
    rows = [[(t["node"]-1, t["dof"]-1, t["coefficient"]) for t in row["terms"]]
            for row in model.get("equations", [])]
    assert all(row["id"] == i for i, row in enumerate(model.get("equations", []), 1))
    return dict(backend=backend, resources=pre["resources"], performance=rec["performance"],
                endpoint=rec["last_accepted"]), rows


def _images(cell):
    """Integer modulo grid, independent of reference-face matching and tolerances."""
    xyz, _, _, _, edge = cell.mesh()
    idx = np.rint(xyz/edge).astype(int)
    n = idx.max(axis=0)
    stride = np.array([1, n[0]+1, (n[0]+1)*(n[1]+1)])
    assert np.array_equal(idx @ stride, np.arange(len(xyz)))
    return (idx % n) @ stride, idx // n, n*stride


def _periodic(cell, rows, constraints, u, r, rf, affine):
    """Check all images, unique unit pivots and R = RF + C^T lambda."""
    master, images, corners = _images(cell)
    fluct = u-affine
    jump = np.max(abs(fluct-fluct[master]))
    class_sum = np.zeros_like(r)
    np.add.at(class_sum, master, r)
    slaves = np.any(images, axis=1)
    slaves[corners] = False
    assert len(rows) == 3*slaves.sum()
    defect = r-rf
    jump_forces = r[corners].copy()
    equation = 0.
    for i, (row, force) in enumerate(zip(rows, constraints["multipliers"], strict=True)):
        node, k, pivot = row[0]
        assert k == i % 3 and pivot == 1 and slaves[node]
        if k == 0:
            current = node
        assert current == node
        if k == 2:
            slaves[node] = False
        # u_s - u_master - sum(u_corner - u_origin) = 0
        coeff = {node: 1, master[node]: -1}
        coeff[0] = coeff.get(0, 0) + sum(images[node])
        for corner, shift in zip(corners, images[node]):
            if shift:
                coeff[corner] = -1
        assert sorted(row) == sorted((j, k, c) for j, c in coeff.items() if c)
        equation = max(equation, abs(sum(c*u[j, d] for j, d, c in row)))
        jump_forces[:, k] += force*images[node]
        for j, d, c in row:
            defect[j, d] -= c*force
    assert not np.any(slaves)
    metrics = dict(jump_mm=jump, equation_mm=equation, class_force_N=np.max(abs(class_sum)),
                   force_recovery_N=np.max(abs(defect)), control_force_N=np.max(abs(rf[corners]-jump_forces)))
    assert constraints["normalized_residual"] <= 1.e-12 and constraints["force_recovery_error"] <= 1.e-9
    for key, value in metrics.items():
        assert value <= (1.e-12 if key.endswith("_mm") else 1.e-9), (key, value)
    return metrics


def _points(cell, frame, errors):
    """Retain a single compact matrix and read CSV in bounded chunks."""
    _, _, conn, _, edge = cell.mesh()
    pos, _, weight = quadrature(cell)
    columns = ["reference_weight"] + [k+l for k in "ES" for l in LABELS]
    fields = np.full((8*len(conn), 13), np.nan)
    count = 0
    with pd.read_csv(frame/"points.csv", float_precision="round_trip", chunksize=32768,
                     usecols=["element_id", "source_label", "native_point", "increment",
                              "formulation", "quadrature", "X", "Y", "Z", *columns]) as chunks:
        for data in chunks:
            assert (data.increment == 1).all() and (data.formulation == NATIVE).all()
            assert (data.quadrature == "hex8_gauss2_corner_sign_v1").all()
            assert data.native_point.between(0, 7).all() and data.element_id.between(1, len(conn)).all()
            assert (data.source_label == data.element_id).all()
            i = ((data.element_id-1)*8+data.native_point).to_numpy()
            check(errors, "coordinates", data[list("XYZ")].values-pos[i], edge.min())
            fields[i] = data[columns].values
            count += len(i)
    assert count == len(fields) and np.isfinite(fields).all()
    check(errors, "weights", fields[:, 0]-weight, weight)
    return fields


def _projection(cell, fields, u, r, errors):
    """Reconstruct Q1 kinematics and the projected virtual-work force independently."""
    xyz, _, conn, _, edge = cell.mesh()
    signs = 2*(xyz[conn[0]]-xyz[conn[0, 0]])/edge-1
    factors = 1+signs[:, None, :]*signs[None, :, :]/np.sqrt(3.)
    gradients = signs[None, :, :]*factors.prod(axis=2, keepdims=True)/(4*edge*factors)
    force = np.zeros_like(r)
    strain_scale = np.max(abs(fields[:, 1:7]))
    for start in range(0, len(conn), 1024):
        nodes = conn[start:start+1024]
        v = fields[8*start:8*(start+len(nodes))].reshape(-1, 8, 13)
        G = np.einsum("eai,qaj->eqij", u[nodes], gradients)
        E = np.stack([G[..., i, i] for i in range(3)] +
                     [G[..., i, j]+G[..., j, i] for i, j in ((0, 1), (0, 2), (1, 2))], axis=2)
        tr = E[:, :, :3].sum(axis=2)
        E[:, :, :3] += ((tr.mean(axis=1, keepdims=True)-tr)/3)[:, :, None]
        check(errors, "projected_strain", E-v[:, :, 1:7], strain_scale)
        # Adjoint of mean-trace projection on the equal-volume Gauss rule.
        stress = v[:, :, 7:].copy()
        p = stress[:, :, :3].mean(axis=2)
        stress[:, :, :3] += (p.mean(axis=1, keepdims=True)-p)[:, :, None]
        S = stress[:, :, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        f = np.einsum("eq,eqij,qaj->eai", v[:, :, 0], S, gradients)
        np.add.at(force, nodes, f)
    check(errors, "virtual_work_force", force-r, np.max(abs(r)))


def extract(cell, strain, bc, path):
    """Return HCP1C moments, audit evidence and v,E,S ordered by element and station."""
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    _require_bc(bc)
    out = path/"out"
    frame = out/"step-1-increment-1"
    meta = read(frame/"frame.json")
    assert meta["frame_kind"] == "accepted_increment" and meta["total_time"] == 1
    assert meta["step"] == meta["increment"] == 1
    info, rows = _receipt(cell, bc, path)
    assert info["endpoint"]["free_residual"] == meta["free_residual"]
    xyz, boundary, _, _, edge = cell.mesh()
    controlled = boundary.copy()
    if bc == "periodic":
        controlled[:] = False
        controlled[0] = True
        controlled[_images(cell)[2]] = True
    assert info["resources"]["active_dofs"] == xyz.size
    assert info["resources"]["free_dofs"] == 3*(~controlled).sum()
    info["reduced_dofs"] = int(3*(~controlled).sum()-len(rows))
    info["equations"] = len(rows)
    errors = {}
    nodes = pd.read_csv(frame/"nodal.csv", float_precision="round_trip").sort_values("node_id")
    assert np.array_equal(nodes.node_id, np.arange(1, len(xyz)+1))
    assert (nodes.source_label == nodes.node_id).all() and (nodes.increment == 1).all()
    for k in "123":
        assert np.array_equal(nodes["restrained"+k], controlled) and (nodes["CF"+k] == 0).all()
    check(errors, "nodes", nodes[list("XYZ")].values-xyz, edge.min())
    u, r, rf = (nodes[[prefix+k for k in "123"]].to_numpy() for prefix in ("U", "R", "RF"))
    affine = xyz @ tensor(strain, True)
    check(errors, "controls", u[controlled]-affine[controlled], np.max(abs(affine)))
    if bc == "periodic":
        info["periodic"] = _periodic(cell, rows, meta["constraints"], u, r, rf, affine)
    else:
        assert not rows and np.max(abs(r-rf)) <= 1.e-9
    assert np.max(abs(r[~boundary])) <= 1.e-9 and np.max(abs(rf[~controlled])) <= 1.e-9
    fields = _points(cell, frame, errors)
    _projection(cell, fields, u, r, errors)
    result = summarize(cell, strain, fields, errors)
    V, W = result["volume"], result["energy"]*result["volume"]
    energy = pd.read_csv(frame/"energy.csv", float_precision="round_trip")
    assert len(energy) == 1 and energy.increment.iloc[0] == 1
    check(errors, "energy_file", energy[["ALLSE", "ALLIE", "ALLWK"]].values-W, W)
    check(errors, "fluctuation_work", .5*np.sum((u-affine)*r), W)
    for name, f in (("boundary", r), ("reaction", rf)):
        force = np.linalg.norm(f, axis=1).sum()
        check(errors, name+"_work", .5*np.sum(u*f)-W, W)
        check(errors, name+"_force", f.sum(axis=0), force)
        check(errors, name+"_moment", np.cross(xyz, f).sum(axis=0), force*xyz.max())
        check(errors, name+"_stress", f.T@xyz/V-tensor(result["stress"]), np.linalg.norm(result["stress"]))
    check(errors, "free_residual", meta["free_residual"], force)
    hashes = fingerprint([out/"receipt.json", out/"solid-model.json", frame/"frame.json",
                          frame/"points.csv", frame/"nodal.csv", frame/"energy.csv"])
    return dict(**result, **info, outputs=hashes, free_residual_N=meta["free_residual"]), fields
