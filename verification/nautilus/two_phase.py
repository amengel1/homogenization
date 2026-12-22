"""Compare C3D8 accepted fields and reactions to the independent point API."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(mode, run, point_reference):
    receipt = json.loads((run / "receipt.json").read_text())
    assert receipt["status"] == "completed" and receipt["runtime_artifact"]["admitted"]
    frames = []
    for path in run.glob("step-*/frame.json"):
        record = json.loads(path.read_text())
        if record["frame_kind"] == "accepted_increment":
            frames.append((record, path.parent))
    frames.sort(key=lambda pair: pair[0]["total_time"])
    times = [record["total_time"] for record, _ in frames]
    assert len(frames) == receipt["accepted_increments"] == receipt["published_increments"]
    assert all(any(abs(t-knot) < 1e-12 for t in times) for knot in (1.0, 1.5, 3.0, 5.0))
    assert math.isclose(sum(record["dt"] for record, _ in frames), 5.0, abs_tol=1e-12)
    schedule = "".join(f'{record["total_time"]:.17g} {record["dt"]:.17g}\n' for record, _ in frames)
    reference = subprocess.check_output([str(point_reference), mode], input=schedule, text=True)
    checkpoints = [tuple(float(value) for value in row.split()) for row in reference.splitlines()]
    assert len(checkpoints) == len(frames)

    peaks = defaultdict(float)
    bounds = {"temperature_K": 1e-11, "stress_MPa": 1e-6, "strain": 1e-11, "state": 1e-11,
              "energy_MPa": 1e-8, "reaction_N": 1e-6, "displacement_mm": 1e-11, "load_N": 1e-10}

    def check(key, actual, expected):
        error = abs(float(actual) - expected)
        assert math.isfinite(error) and error <= bounds[key], (key, actual, expected, error, context)
        peaks[key] = max(peaks[key], error)

    labels = ("11", "22", "33", "12", "13", "23")
    for (record, directory), reference in zip(frames, checkpoints):
        context = (mode, record["step"], record["increment"], record["total_time"])
        temperature, axial = reference[:2]
        stress = reference[2:8]
        assert all(value == 0 for value in stress[3:])
        state = reference[8:29]
        elastic, intrinsic, numerical = reference[29:]
        points = csv_rows(directory / "points.csv")
        slots = csv_rows(directory / "statev.csv")
        raw = csv_rows(directory / "umat-raw-energy.csv")
        nodes = csv_rows(directory / "nodal.csv")
        assert len(points) == len(raw) == len(nodes) == 8 and len(slots) == 8 * 23
        assert len({(int(row["native_point"]), int(row["SDV"])) for row in slots}) == 8 * 23
        for point in points:
            check("temperature_K", point["TEMP"], temperature)
            for label, target_s, target_e in zip(labels, stress, (axial, 0., 0., 0., 0., 0.)):
                check("stress_MPa", point["S"+label], target_s)
                check("strain", point["E"+label], target_e)
        for slot in slots:
            index = int(slot["SDV"])
            if index <= 21:
                check("state", slot["value"], state[index-1])
            else:
                check("energy_MPa", slot["value"], (intrinsic, numerical)[index-22])
        for point in raw:
            check("energy_MPa", point["raw_SSE"], elastic)
            check("energy_MPa", point["raw_SPD"], 0.)
            check("energy_MPa", point["raw_SCD"], intrinsic)
        for node in nodes:
            right = float(node["X"]) == 1.0
            check("displacement_mm", node["U1"], axial if right else 0.)
            check("displacement_mm", node["U2"], 0.)
            check("displacement_mm", node["U3"], 0.)
            if mode == "force" and right:
                check("load_N", node["CF1"], 35.0*min(record["total_time"], 1.0))
                check("reaction_N", node["RF1"], 0.)
            else:
                check("reaction_N", node["RF1"], (1 if right else -1) * stress[0]/4.0)
    return {"mode": mode, "accepted_increments": len(frames), "cutbacks": receipt["cutbacks"],
            "maximum_absolute_errors": dict(peaks), "bounds": bounds}


if __name__ == "__main__":
    mode, run, point_reference = sys.argv[1:]
    print(json.dumps(compare(mode, Path(run), Path(point_reference)), indent=2))
