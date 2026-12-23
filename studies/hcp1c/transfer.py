"""Write the independent affine side of the ORTHO-8-v1 comparison contract."""
import csv
import json

import numpy as np

from host import NATIVE, digest, read
from model import (BASIS, Cell, E_NAMES, LABELS, LOADS, S_NAMES, SYNTHETIC,
                   config, deck, rotate, stiffness)
from moments import TOL, check, superpose
from study import case_path, tangent


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda a: a.tolist(), allow_nan=False)+"\n")


def fields(root, cell, name):
    f = root/"fields"/(cell.key+"-"+name+".npy")
    assert digest(f) == read(case_path(root, cell, name))["field_hash"]
    return np.load(f, mmap_mode="r")


def basis(root, cell, errors):
    a = [fields(root, cell, name) for name in BASIS]
    C = tangent(root, cell)
    check(errors, "reciprocity", C-C.T, np.max(abs(C)))
    if cell.family == "homogeneous":
        expected = rotate(stiffness(SYNTHETIC), cell.rotations()[3])
        check(errors, "homogeneous_C", C-expected, np.max(abs(C)))
    compare(root, cell, "MIX", superpose(a, LOADS["MIX"]), errors)
    return a, C


def compare(root, cell, name, predicted, errors):
    observed = fields(root, cell, name)
    np.testing.assert_array_equal(observed[:, 0], predicted[:, 0])
    for tag, sl in (("strain", slice(1, 7)), ("stress", slice(7, 13))):
        check(errors, name+"_"+tag, predicted[:, sl]-observed[:, sl],
              np.max(abs(observed[:, sl])))
    v, e, s = predicted[:, 0], predicted[:, 1:7], predicted[:, 7:]
    actual = read(case_path(root, cell, name))["energy"]
    check(errors, name+"_work", .5*v@np.einsum("ij,ij->i", e, s)/v.sum()-actual, actual)


def ortho(root, out, homogeneous=False):
    folder = out/"ORTHO-8-v1"
    if homogeneous:
        folder /= "homogeneous"
    folder.mkdir(exist_ok=True, parents=True)
    family = "homogeneous" if homogeneous else "ortho"
    rotation = Cell(family, 1).rotations()[Cell(family, 1).classes()]
    provenance = root/"provenance.json"
    manifest = dict(contract="ORTHO-8-v1", bc="affine", homogeneous=homogeneous,
                    source=read(provenance) if provenance.exists() else {},
                    identifiers=read(root/"identity.json")["hashes"],
                    units=dict(length="mm", force="N", stress="MPa", strain="1",
                               energy_density="MPa", volume="mm^3"),
                    components=LABELS, engineering_shear_strain=True, physical_shear_stress=True,
                    engineering=dict(zip("E1 E2 E3 nu12 nu13 nu23 G12 G13 G23".split(), SYNTHETIC)),
                    axes_columns_abc_by_grain=rotation, loads=LOADS, formulation=NATIVE,
                    boundary="All exterior DOFs u=H X, H symmetric with half engineering shears",
                    geometry="Unit cube at origin, element, grain and node labels x-fast from 1",
                    tolerances=dict(scaled=TOL, covariance_psd=1e-12),
                    incomplete=[], meshes={}, cases={})
    with (folder/"cases.csv").open("w", newline="") as f, (folder/"grains.csv").open("w", newline="") as g:
        wc, wg = csv.writer(f), csv.writer(g)
        wc.writerow(["bc","m","case","volume_mm3","energy_density_MPa", *E_NAMES, *S_NAMES])
        wg.writerow(["bc","m","case","grain","volume_mm3", *S_NAMES])
        for m in (1, 2, 4):
            cell = Cell(family, m)
            x, boundary, conn, grain, edge = cell.mesh()
            (folder/f"m{m}.toml").write_text(config(cell))
            entry = dict(nodes=len(x), free_nodes=int((~boundary).sum()), elements=len(conn),
                         spacing_mm=edge, element_to_grain_1_based=grain+1, checks={})
            manifest["meshes"][m] = entry
            complete = True
            for name, strain in LOADS.items():
                key = f"m{m}-{name}"
                source = case_path(root, cell, name)
                if not source.exists():
                    manifest["incomplete"].append(key)
                    complete = False
                    continue
                a = read(source)
                wc.writerow(["affine",m,name,a["volume"],a["energy"],*strain,*a["stress"]])
                for j, (v, s) in enumerate(zip(a["grain"]["volume"], a["grain"]["mean"]), 1):
                    wg.writerow(["affine",m,name,j,v,*s])
                manifest["cases"][key] = dict(input=a["input"], backend=a["backend"]["name"],
                                              receipt_sha256=a["outputs"]["receipt.json"])
                if name == "MIX":
                    (folder/f"{key}.inp").write_text(deck(cell, strain))
                    assert digest(folder/f"{key}.inp") == a["input"]["deck"]
            if complete:
                _, C = basis(root, cell, entry["checks"])
                entry["original_C_MPa"] = C
                np.savetxt(folder/f"m{m}-C-MPa.csv", C, delimiter=",", header=",".join(BASIS), comments="")
    save(folder/"manifest.json", manifest)
    (folder/"README.md").write_text("""# ORTHO-8-v1 affine replay

Record the source revisions for both calculations. Join cases by m and case and grain rows by m, case and grain.
Keep bc as a label. Use identical projected spaces, coordinates and prescribed engineering strains.
Check the homogeneous subdirectory against the rotated crystal first. Divide the six original
global stresses by 0.001 in column order to recover C in MPa. Test MIX against C times its strain
and half the stress power. For heterogeneous pairs compare energy densities at identical strain.
Require periodic minus affine to be at most 2e-9 times the larger absolute energy after confirming
both equilibrium errors are below that scale. Investigate failures before physical interpretation.
No componentwise stiffness inequality is expected. No periodic result has been read here.
""")
    return manifest
