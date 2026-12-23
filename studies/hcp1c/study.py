"""Opt-in HCP1C workflow. Run with -B and ordinary (assertion-enabled) Python."""
import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from host import Campaign, atomic, digest, read
from model import BASIS, DIRECTIONS, LOADS, Cell, axial

SETTINGS = [(298, 1.), (298, .2), (773, 1.), (773, .2)]
REPEATS = {2: 10, 4: 100, 8: 4}


def controls():
    yield Cell("homogeneous", 1), "MIX"
    yield Cell("layers", 2), "G12"
    for m in (1, 2, 4):
        for family in ("homogeneous", "ortho"):
            for name in LOADS:
                if m != 1 or family != "homogeneous" or name != "MIX":
                    yield Cell(family, m), name


def schedule():
    """First visits are pilots, using the exact production inputs."""
    yield from controls()
    for m in (2, 4, 8):
        yield Cell("ti", m, 298), "E33"
    for K, r in SETTINGS:
        for name in LOADS:
            yield Cell("ti", 4, K, r), name
        yield Cell("ti", 4, K, r), "T3"
    for p in range(10):
        for K, r in SETTINGS:
            yield Cell("ti", 4, K, r, p), "E33"
    for m in (2, 8):
        for K, r in SETTINGS:
            yield Cell("ti", m, K, r), "E33"
    for p in range(10, 100):
        yield Cell("ti", 4, 298, 1., p), "E33"
    for p in range(10):
        for K, r in SETTINGS:
            yield Cell("classes", 4, K, r, p), "E33"
            yield Cell("ti", 2, K, r, p), "E33"
    for m in (2, 4):
        for K in (298, 773):
            yield Cell("stack", m, K, .2), "E33"
    for m in (2, 8):
        for K, r in SETTINGS:
            for name in LOADS:
                yield Cell("ti", m, K, r), name
    for p in range(10, 100):
        for K, r in SETTINGS[1:]:
            yield Cell("ti", 4, K, r, p), "E33"
    for p in range(1, REPEATS[8]):
        for K, r in SETTINGS:
            yield Cell("ti", 8, K, r, p), "E33"


def case_path(root, cell, name):
    return root/"cases"/f"{cell.key}-{name}.json.gz"


def tangent(root, cell):
    C = np.array([read(case_path(root, cell, name))["stress"] for name in BASIS]).T/.001
    assert np.linalg.eigvalsh((C+C.T)/2).min() > 0
    assert np.max(abs(C-C.T)) < 2e-9*np.max(abs(C))
    return C


def selected(root):
    s = [read(case_path(root, Cell("ti", 4, 298, 1., p), "E33"))["stress"][2]
         for p in range(100)]
    return dict(zip(("low", "middle", "high"), np.argsort(s)[[0, 49, -1]].tolist()))


def selections(ids):
    for p in ids.values():
        for name in LOADS:
            yield Cell("ti", 4, 298, 1., p), name


def produce(root, mode):
    runner = Campaign(root)
    jobs = list(dict.fromkeys(schedule()))
    if mode == "smoke":
        jobs = [(Cell("homogeneous", 1), "MIX"), (Cell("layers", 2), "G12"),
                (Cell("ortho", 1), "MIX"), (Cell("ti", 2, 298), "E33")]
    elif mode == "pilot":
        jobs = jobs[:len(list(controls()))+3]
    done = []
    meta = dict(stage=mode, runner=digest(Path(__file__)), environment=digest(root/"identity.json"),
                planned=[cell.key+"-"+name for cell, name in jobs], completed=done,
                next_command="python -B studies/hcp1c/study.py resume --root $R")
    for cell, name in jobs:
        if name == "T3":
            e = np.linalg.solve(tangent(root, cell), 100*axial(DIRECTIONS[name])[0])
        else:
            e = LOADS[name]
        runner.solve(cell, name, e)
        done.append(cell.key+"-"+name)
        if len(done) == 1 or len(done) % 10 == 0:
            atomic(root/(mode+".json"), meta)
    if mode in ("production", "resume"):
        meta["selected"] = selected(root)
        for cell, name in selections(meta["selected"]):
            key = cell.key+"-"+name
            if key not in done:
                meta["planned"].append(key)
                runner.solve(cell, name, LOADS[name])
                done.append(key)
    atomic(root/(mode+".json"), meta)
    print(f"Verified {len(done)} independent jobs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "production", "resume", "reduce", "report"))
    parser.add_argument("--root", type=Path, required=True, help="Dedicated study output directory")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not use Python optimization")
    if args.mode == "reduce":
        from reduction import reduce_study
        reduce_study(args.root)
    elif args.mode == "report":
        from report import render
        render(args.root)
    else:
        produce(args.root, args.mode)
