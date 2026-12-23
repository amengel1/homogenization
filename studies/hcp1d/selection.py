"""Freeze paired inputs against the verified HCP1C delivery before any Ti solves."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from model import PERMS, population, LOADS

CONDITIONS = [(773, .2), (773, 1.), (298, .2), (298, 1.)]
BCS = ("affine", "periodic")


def plan(data):
    labels = np.loadtxt(data/"assignments.csv", skiprows=1, delimiter=",", dtype=int)
    q = np.loadtxt(data/"orientations.csv", skiprows=1, delimiter=",")
    np.testing.assert_array_equal(labels[:, 0], np.arange(100))
    np.testing.assert_array_equal(labels[:, 1:], PERMS+1)
    np.testing.assert_array_equal(population(), q)
    return dict(protocol="HCP1D", conditions_K_r=CONDITIONS, bc=BCS,
                primary="773 K r=0.2 P00 T3 100 MPa. Compare SD and E to HCP1A",
                meshes=[2, 4, 8], fine_gate="after all P00 m4, measured admission, flat 773 first",
                direct_loads={k:v.tolist() for k,v in LOADS.items()},
                reconstruction_MPa=(100*np.eye(6)[:3]).tolist(),
                arrangement="E33 at m4, P01 through P10 in order, exclude P00 from paired SE",
                controls="ORTHO-8-v1 and homogeneous, six basis strains and MIX",
                tolerance="scaled 2e-9 for work, station replay, boundary and reciprocity",
                map_by_grain_1_based={f"P{i:02}":row for i,*row in labels[:11].tolist()},
                texture=q.tolist(), hashes={s.name: hashlib.sha256(s.read_bytes()).hexdigest()
                                             for s in (data/"orientations.csv", data/"assignments.csv")})


if __name__ == "__main__":
    print(json.dumps(plan(Path(sys.argv[1])), indent=2))
