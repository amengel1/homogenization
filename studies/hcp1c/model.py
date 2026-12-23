"""Exact inputs, active rotations and affine exterior decks for HCP1C."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "models/polycrystal/examples"
sys.path.insert(0, str(EXAMPLES))
import point

LABELS = "11 22 33 12 13 23".split()
E_NAMES = "e11 e22 e33 g12 g13 g23".split()
S_NAMES = ["s"+x for x in LABELS]
BASIS = [x.upper() for x in E_NAMES]
LOADS = dict(zip(BASIS, np.eye(6)*.001))
LOADS["MIX"] = np.array([6, -3, 2, 4, -5, 7]) / 10000
DIRECTIONS = dict(T3=[0, 0, 1], T1=[1, 0, 0], T45=np.array([1, 0, 1])/np.sqrt(2))
SYNTHETIC = [100000., 100000., 150000., .25, .20, .20, 40000., 48000., 48000.]
C_AXES = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1],
          [1, -1, 2], [2, 1, -1], [-1, 2, 1], [1, 2, 3]]
PERM_SEED = 20261223
PAIRS = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])


def tensor(x, strain=False):
    a, b, c, d, e, f = x
    if strain:
        d, e, f = d/2, e/2, f/2
    return np.array([[a, d, e], [d, b, f], [e, f, c]])


def axial(n):
    t = np.outer(n, n)[PAIRS]
    return t, t * [1, 1, 1, 2, 2, 2]


def frame(axis):
    c = axis / np.linalg.norm(axis)
    a = np.eye(3)[int(abs(c[0]) > .9)]
    a -= a.dot(c)*c
    a /= np.linalg.norm(a)
    return np.column_stack([a, np.cross(c, a), c])


def rotation(q):
    w, x, y, z = q/np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2*(w*skew + skew@skew)


def rotate(C, R):
    """Push forward fourth-order elasticity via six physical test strains."""
    def column(e):
        local = R.T @ tensor(e, True) @ R
        s = C @ (local[PAIRS]*[1, 1, 1, 2, 2, 2])
        return (R @ tensor(s) @ R.T)[PAIRS]
    return np.stack([column(e) for e in np.eye(6)], axis=1)


def stiffness(data):
    a, b, c, d, e, f, *g = data
    S = np.diag(1/np.array([a, b, c, *g]))
    S[0, 1] = S[1, 0] = -d/a
    S[0, 2] = S[2, 0] = -e/a
    S[1, 2] = S[2, 1] = -f/b
    assert np.linalg.eigvalsh(S).min() > 0
    return np.linalg.inv(S)


@lru_cache
def constants(K):
    if not K:
        return SYNTHETIC
    # Query the verified law with just one identity crystal. Host order and MPa.
    p = point.properties([[1., 1., 0., 0., 0.]], mode=1)
    C = point.call(p, np.zeros(6), K)[1]
    np.testing.assert_allclose(C[3, 3], (C[0, 0]-C[0, 1])/2, rtol=1e-12)
    S = np.linalg.inv(C)
    E = 1/np.diag(S)[:3]
    data = [*E, -S[0, 1]*E[0], -S[0, 2]*E[0], -S[1, 2]*E[1], *np.diag(C)[3:]]
    np.testing.assert_allclose(stiffness(data), C, rtol=1e-12, atol=1e-8)
    return data


@lru_cache
def population(repeated=False):
    if not repeated:
        return point.random_grains(64, seed=2021)
    a = point.load_grains(EXAMPLES/"weighted.csv")
    a[:, 0] = np.array([32, 19, 13])/64
    return a


def assignments():
    rng = np.random.default_rng(PERM_SEED)
    table = np.array([np.arange(64)] + [rng.permutation(64) for _ in range(99)])
    assert len(np.unique(table, axis=0)) == 100
    return table


PERMS = assignments()


@dataclass(frozen=True)
class Cell:
    family: str
    m: int
    K: int = 0
    r: float = 1.
    perm: int = 0

    @property
    def key(self):
        return f"{self.family}-{self.K}-r{self.r:g}-m{self.m}-p{self.perm:02}"

    def classes(self):
        if self.family == "homogeneous":
            return np.full(8, 3)
        if self.family == "layers":
            return np.repeat([0, 1], 4)
        if self.family == "ortho":
            return np.arange(8)
        p = PERMS[self.perm]
        if self.family == "classes":
            return np.repeat([0, 1, 2], [32, 19, 13])[p]
        if self.family == "stack":
            return np.tile(p, 5)
        assert self.family == "ti"
        return p

    def rotations(self):
        if not self.K:
            return np.array(list(map(frame, C_AXES)))
        return np.array([rotation(q) for q in population(self.family == "classes")[:, 1:]])

    def mesh(self):
        counts = (2, 2, 2) if not self.K else (4, 4, 20 if self.family == "stack" else 4)
        return mesh(counts, self.m, self.r)


def grid(shape):
    return np.indices(shape[::-1])[::-1].reshape(3, -1).T


@lru_cache(maxsize=5)
def mesh(counts, m, r):
    n = np.array(counts)*m
    edge = np.array([1., 1., r])*r**(-1/3)/np.prod(counts)**(1/3)/m
    nodes = grid(n+1)
    exterior = np.any((nodes == 0) | (nodes == n), axis=1)
    cells = grid(n)
    grains = (cells//m) @ [1, counts[0], counts[0]*counts[1]]
    a, b = n[0]+1, (n[0]+1)*(n[1]+1)
    conn = (cells @ [1, a, b])[:, None]+[0, 1, a+1, a, b, b+1, b+a+1, b+a]
    return nodes*edge, exterior, conn, grains, edge


def deck(cell, e):
    xyz, boundary, conn, gid, _ = cell.mesh()
    ids = cell.classes()
    axes = cell.rotations()[ids]
    data = constants(cell.K)

    def numbers(values):
        return ", ".join(f"{v:.17g}" for v in values)

    rows = ["*Node"] + [f"{i}, "+numbers(x) for i, x in enumerate(xyz, 1)]
    rows.append("*Element, type=C3D8")
    rows.extend(f"{i}, "+", ".join(map(str, nodes)) for i, nodes in enumerate(conn+1, 1))
    for j, R in enumerate(axes, 1):
        rows.append(f"*Elset, elset=G{j}")
        elems = np.flatnonzero(gid == j-1)+1
        for start in range(0, len(elems), 16):
            rows.append(", ".join(map(str, elems[start:start+16])))
        rows.extend([f"*Orientation, name=A{j}, system=RECTANGULAR, definition=COORDINATES",
                     numbers(R[:, :2].T.ravel()),
                     f"*Solid Section, elset=G{j}, material=M{j}, orientation=A{j}",
                     f"*Material, name=M{j}", "*Elastic, type=ENGINEERING CONSTANTS",
                     numbers(data[:8]), numbers(data[8:])])
    rows += ["*Step, name=VIRGIN, nlgeom=NO", "*Static", "1., 1., 1., 1.", "*Boundary"]
    u = xyz @ tensor(e, True)
    for i in np.flatnonzero(boundary):
        rows.extend(f"{i+1}, {k}, {k}, {v:.17g}" for k, v in enumerate(u[i], 1))
    return "\n".join(rows+["*End Step", ""])


def config(cell):
    dense = 3*len(cell.mesh()[0]) <= 256
    linear = 'backend = "dense"' if dense else (
        'backend = "petsc"\nmethod = "direct_lu"\nfactor_package = "mumps"')
    return f'schema_version = 1\n[linear]\n{linear}\n'
