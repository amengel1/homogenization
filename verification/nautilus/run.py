"""Real installed gateway, nautilus-point and projected C3D8 comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import two_phase

here = Path(__file__).resolve().parent
examples = here.parents[1]/"models/polycrystal/examples"
sys.path.insert(0, str(examples))
from point import call, load_grains, names, properties, state_size, upper, write_card

grains = load_grains(examples/"weighted.csv")
mixed = np.array([.001, -.0002, -.0004, .0008, .0012, -.0006])
history = [(mixed, 298.), (mixed, 612.), (mixed*0, 612.), (mixed, 298.)]


def digest(image):
    return hashlib.sha256(image.read_bytes()).hexdigest()


def execute(cmd, log, *, rejected=False):
    with log.open("w") as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    if bool(result.returncode) != rejected:
        raise RuntimeError(f"Unexpected exit {result.returncode} in {log}: {log.read_text()[:400]}")


def solve(out, name, deck, *, material="hcp", threads=1, thermal=True, rejected=False):
    config = out/(name+".toml")
    profile = "nodal-fields" if thermal else "virgin"
    config.write_text(f'''schema_version = 1
[external]
umat_profile = "fixed-frame-projected-{profile}-v1"
thread_safe = true
[parallel]
assembly_threads = {threads}
''')
    image = out/(material+".so")
    run = out/name
    log = out/(name+".log")
    start = perf_counter()
    execute(["nautilus", "run", deck, "--config", config, "--user", image,
             "--user-sha256", digest(image), "--trust-user-library",
             "--output-directory", run], log, rejected=rejected)
    seconds = perf_counter()-start
    if rejected and name == "invalid":
        failure = json.loads((run/"receipt.json").read_text())
        assert failure["status"] == "incomplete"
        assert failure["cutbacks"] == failure["retries"] == failure["accepted_increments"] == 0
        assert "PNEWDT must be finite and positive" in failure["diagnostic"]
        assert "Kelvin temperature outside complete table" in log.read_text()
        return dict(expected_runtime_rejection=failure["diagnostic"], retries=0)
    if rejected:
        reason = log.read_text().splitlines()[0].split("cube.inp:")[-1]
        assert "keyword requires explicit NAME" in reason
        return {"expected_preflight_rejection": reason}
    info = json.loads((run/"receipt.json").read_text())
    assert info["status"] == "completed" and info["runtime_artifact"]["admitted"]
    parallel = info["parallel_execution"]
    assert parallel["effective_assembly_threads"] == threads
    return dict(seconds=seconds, workers=parallel["effective_assembly_threads"],
                policy=parallel["callback_policy"], increments=info["accepted_increments"],
                cutbacks=info["cutbacks"])


def displacement(xyz, e):
    # Upper triangular displacement gradient satisfies all six cube restraints.
    return np.array([[e[0], e[3], e[4]], [0, e[1], e[5]], [0, 0, e[2]]]) @ xyz


def patch(out, p):
    # Eight unit cubes. Prescribe only the exterior, leaving the centre free.
    card = out/"card.inp"
    write_card(card, p)
    nodes = {1+x+3*y+9*z: (x,y,z) for x in range(3) for y in range(3) for z in range(3)}
    text = ["*Node, nset=ALLN"] + [f"{i}, {x}, {y}, {z}" for i,(x,y,z) in nodes.items()]
    text.append("*Element, type=C3D8, elset=BLOCK")
    for j, start in enumerate((1,2,4,5,10,11,13,14), 1):
        text.append(", ".join(map(str, [j]+[start+k for k in (0,1,4,3,9,10,13,12)])))
    text.extend(["*Solid Section, elset=BLOCK, material=HCP", card.read_text().rstrip(),
                 "*Initial Conditions, type=TEMPERATURE", "ALLN, 298."])
    for step,(e,T) in enumerate(history, 1):
        text.extend([f"*Step, name=PATH{step}, nlgeom=NO", "*Static", "1.,1.,1.e-6,1.", "*Boundary"])
        for i,xyz in nodes.items():
            if i != 14:
                for k,u in enumerate(displacement(xyz,e), 1):
                    text.append(f"{i}, {k}, {k}, {u:.17g}")
        text.extend(["*Temperature", f"ALLN, {T}", "*End Step"])
    path = out/f"patch{int(p[2])}.inp"
    path.write_text("\n".join(text)+"\n")
    return path


def point_case(out, p):
    image = out/"hcp.so"
    request = out/"point.toml"
    text = f'''schema = "nautilus.point.v1"
[units]
stress = "MPa"
length = "mm"
time = "s"
[material]
law = "umat"
name = "HCP"
properties = {p.tolist()}
nstatv = {state_size(p)}
digest = "{digest(image)}"
virgin_zero = true
raw_energy_basis = "MPa"
[site]
material = 1
element = 1
point = 0
callback_point = 1
reference_position = [0.2, 0.2, 0.2]
characteristic_length = 1.0
[controls]
increment = 1.0
minimum = 1e-08
maximum = 1.0
adaptive = true
max_attempts = 10
max_increments = 10
[output]
tangents = true
[verification]
perturbation = 1e-07
absolute = 1e-05
relative = 1e-07
[initial]
fields = []
temperature = 298.0
[[steps]]
name = "cycle"
'''
    for i,(e,T) in enumerate(history, 1):
        text += f"""[[steps.knots]]
time = {i}.0
strain = {e.tolist()}
temperature = {T}
fields = []
"""
    request.write_text(text)
    execute(["nautilus-point", "check", request, "--library", image], out/"point-check.log")
    execute(["nautilus-point", "run", request, "--library", image, "--trust-user-library",
             "--output", out/"point"], out/"point.log")


# Absolute floors in engineering units. These bound roundoff near unloaded states.
limits = dict(stress=1e-8, strain=1e-12, temperature=1e-10, energy=1e-10,
              means=1e-8, raw=1e-6, displacement=1e-12, force=1e-8, tangent=1e-7)


def check(peaks, key, actual, expected):
    x = np.asarray(actual, float)
    y = np.asarray(expected, float)
    assert x.shape == y.shape
    np.testing.assert_allclose(x, y, rtol=1e-11, atol=limits[key], equal_nan=False)
    peaks[key] = max(peaks.get(key, 0.), float(np.max(abs(x-y))))


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check_state(peaks, values, means, raw):
    assert len(values) == (0 if means is None else len(means)*(6 if raw is None else 27))
    if means is not None:
        state = np.array(values, float).reshape(len(means), -1)
        check(peaks, "means", state[:, :6], means)
        if raw is not None:
            check(peaks, "raw", state[:, 6:], raw[:, upper[0], upper[1]])


def check_point(run, p):
    info = json.loads((run/"point.json").read_text())
    assert info["verification"] == "passed"
    data = rows(run/"accepted.csv")
    assert len(data) == info["accepted"] == len(history)
    peaks = {}
    for row,(e,T) in zip(data, history):
        s,J,_,w,means,raw = call(p,e,T)
        check(peaks, "temperature", row["temperature"], T)
        check(peaks, "stress", [row["stress_"+i] for i in names], s)
        check(peaks, "strain", [row["strain_"+i] for i in names], e)
        check(peaks, "energy", [row["raw_"+i] for i in ("sse","spd","scd")], [w,0,0])
        check(peaks, "tangent", [[row[f"tangent_{i}_{j}"] for j in names] for i in names], J)
        check_state(peaks, [row[f"statev_{i+1}"] for i in range(state_size(p))], means, raw)
    return dict(max_abs=peaks, accepted=len(data),
                max_fd=max(float(r["max_absolute"]) for r in rows(run/"verification.csv")))


def check_fe(run, p, tension=False):
    peaks = {}
    if tension:
        model = json.loads((run/"receipt.json").read_text())["preflight"]["model"]
        assert model["initial_temperature"] == 298 and model["temperature_increment"] == 0
        stress = [0,0,100.,0,0,0]
        e = np.linalg.solve(call(p, np.zeros(6), 298.)[1], stress)
        path = [(e, 298.)]
    else:
        path = history
    count = 8 if tension else 64
    for step,(e,T) in enumerate(path, 1):
        folder = run/f"step-{step}-increment-1"
        s,_,_,w,means,raw = call(p,e,T)
        points = rows(folder/"points.csv")
        energies = rows(folder/"umat-raw-energy.csv")
        slots = rows(folder/"statev.csv")
        nodes = rows(folder/"nodal.csv")
        assert len(points) == len(energies) == count and len(slots) == count*state_size(p)
        assert len(nodes) == (8 if tension else 27)
        def station(row):
            return int(row["element_id"]), int(row["native_point"])
        ids = {(i+1,j) for i in range(count//8) for j in range(8)}
        assert set(map(station,points)) == set(map(station,energies)) == ids
        state = {(station(row), int(row["SDV"])):row["value"] for row in slots}
        for row in points:
            check(peaks, "stress", [row["S"+i] for i in names], s)
            check(peaks, "strain", [row["E"+i] for i in names], e)
            if not tension:
                check(peaks, "temperature", row["TEMP"], T)
            check_state(peaks, [state[station(row),i+1] for i in range(state_size(p))], means, raw)
        for row in energies:
            check(peaks, "energy", [row["raw_"+i] for i in ("SSE","SPD","SCD")], [w,0,0])
        resultant = np.zeros(3)
        for row in nodes:
            xyz = np.array([float(row[i]) for i in "XYZ"])
            check(peaks, "displacement", [row["U"+i] for i in "123"], displacement(xyz,e))
            if tension:
                reaction = np.zeros(3)
                force = [0,0,25*(2*xyz[2]-1)]
            else:
                # Uniform face tractions. Each adjacent unit face contributes 1/4.
                area = np.where(xyz==1, 1., .5)
                normal = (xyz-1)*area.prod()/area
                reaction = s[[[0,3,4],[3,1,5],[4,5,2]]] @ normal
                force = np.zeros(3)
            for key,expected in (("CF",force),("RF",reaction)):
                values = np.array([float(row[key+i]) for i in "123"])
                check(peaks, "force", values, expected)
                resultant += values
        check(peaks, "force", resultant, np.zeros(3))
    result = dict(max_abs=peaks, points_per_step=count, state_width=state_size(p))
    if tension:
        result.update(axial_means=means[:,2].tolist(), strain=e.tolist(), sse=w)
    return result


def compare_threads(out):
    # Compare the complete physical CSV rows, including all station identities.
    for step in range(1,5):
        for field in ("points", "nodal", "statev", "umat-raw-energy", "energy"):
            def data(n):
                return (out/f"mode1-threads{n}/step-{step}-increment-1/{field}.csv").read_bytes()
            assert data(1) == data(2), (step,field)
    return "physical CSVs byte-identical"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    out = parser.parse_args().prepared.resolve()
    report = {}
    full = properties(grains)
    point_case(out, full)
    report["original"] = solve(out, "original", examples/"cube.inp", thermal=False, rejected=True)
    # The deck change must be purely syntactic.
    cube = (examples/"cube.inp").read_text()
    named = (here/"tension.inp").read_text()
    assert named == cube.replace("*Step,", "*Step, name=TENSION,")
    (out/"invalid.inp").write_text(named.replace("ALLN, 298.", "ALLN, 999."))
    report["invalid"] = solve(out, "invalid", out/"invalid.inp", thermal=False, rejected=True)
    report["tension"] = solve(out, "tension", here/"tension.inp", thermal=False)
    for mode in (1, 0, 2):
        card = properties(grains, mode=mode)
        deck = patch(out, card)
        for threads in ((1, 2) if mode==1 else (1,)):
            name = f"mode{mode}-threads{threads}"
            report[name] = solve(out, name, deck, threads=threads)
    for mode in ("displacement", "force"):
        name = "two-"+mode
        report[name] = solve(out, name, here/f"{mode}-cube-dyadic.inp", material="two")
        report[name].update(two_phase.compare(mode, out/name, out/"reference"))
    report["limits"] = limits
    report["point"] = check_point(out/"point", full)
    report["tension"].update(check_fe(out/"tension", full, True))
    assert report["tension"]["increments"] == 1
    for mode,threads in [(1,1), (1,2), (0,1), (2,1)]:
        name = f"mode{mode}-threads{threads}"
        assert report[name]["increments"] == len(history)
        report[name].update(check_fe(out/name, properties(grains, mode=mode)))
    report["parallel"] = compare_threads(out)
    print(json.dumps(report, indent=2))
