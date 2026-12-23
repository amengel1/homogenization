"""Material card and single-point caller for the actual GNU UMAT shared library."""
import ctypes as ct
import os
from pathlib import Path
import numpy as np

names = ["11", "22", "33", "12", "13", "23"]
upper = np.triu_indices(6)
columns = ["weight", "qw", "qx", "qy", "qz"]


def random_grains(count=500, seed=2021):
    # Uniform points on S^3 project to uniform active rotations in SO(3).
    q = np.random.default_rng(seed).standard_normal((count, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    return np.column_stack((np.full(count, 1/count), q))


def uniform_axes(n):
    """Integrate over the crystal c-axis on the unit sphere.

    Use n Gauss points in cos(theta) and 2n equally spaced azimuths.
    Rotation about c is immaterial for hexagonal elasticity. This grid
    alone would be insufficient for a general slip law.
    """
    if n < 1:
        raise ValueError("Use a positive Gauss order")
    z, weights = np.polynomial.legendre.leggauss(n)
    rows = []
    for x, w in zip(z, weights):
        c, s = np.sqrt((1+x)/2), np.sqrt((1-x)/2)
        for phi in np.arange(2*n)*np.pi/n:
            rows.append([w/(4*n), c, -s*np.sin(phi), s*np.cos(phi), 0.])
    return np.array(rows)


def load_grains(path):
    with open(path) as f:
        if f.readline().strip().split(",") != columns:
            raise ValueError("Expected weight,qw,qx,qy,qz")
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    if data.shape[1] != 5 or not np.isfinite(data).all() or np.any(data[:, 0] <= 0):
        raise ValueError("Expected five finite values and positive weights")
    if np.any(np.linalg.norm(data[:, 1:], axis=1) < 1e-12):
        raise ValueError("Zero quaternion")
    return data


def properties(grains, axes=(1, 1, 1), metal=1, order=12, moments=None, frame=(1, 0, 0, 0),
               *, mode=None):
    """Preserve moments=False/True. Explicit mode=2 requests only macro fields."""
    if mode is not None and moments is not None:
        raise ValueError("Choose either moments or mode")
    if mode is None:
        if moments not in (None, False, True):
            raise ValueError("Use mode=2 for macro only")
        mode = 1 if moments is None else int(moments)
    grains = np.asarray(grains, dtype=float)
    if grains.ndim != 2 or grains.shape[1] != 5 or len(axes) != 3 or len(frame) != 4:
        raise ValueError("Expected N x 5 orientations, three axes and a quaternion")
    card = np.r_[metal, order, mode, axes, frame, grains.ravel()].astype(float)
    validate(card)
    return card


def state_size(p):
    if len(p) < 15 or (len(p)-10) % 5 or p[2] not in (0, 1, 2):
        raise ValueError("Invalid card length or output mode")
    return (6, 27, 0)[int(p[2])] * ((len(p)-10)//5)


def validate(p):
    state_size(p)
    if not np.isfinite(p).all() or p[0] not in (1, 2, 3) or p[1] not in range(4, 33):
        raise ValueError("Expected finite values, metal 1–3 and integer order 4–32")
    axes = sorted(p[3:6])
    if axes[0] < 0 or axes[1] <= 0 or (axes[0] and axes[0]/axes[2] < 1e-6):
        raise ValueError("Invalid ellipsoid or laminate")
    rows = p[10:].reshape(-1, 5)
    norms = np.linalg.norm(np.vstack((p[6:10], rows[:, 1:])), axis=1)
    weights = rows[:, 0]
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("Invalid rotation")
    if not np.isfinite(weights.sum()) or np.any(weights <= 0) or np.any(weights/weights.sum() == 0):
        raise ValueError("Expected positive orientation fractions")


def write_card(path, props):
    # Eight constants per line. Use decimal reals even for integer codes.
    validate(props)
    with open(path, "w") as f:
        f.write(f"*Material, name=HCP\n")
        if state_size(props):
            f.write(f"*Depvar\n{state_size(props)}\n")
        f.write(f"*User Material, constants={len(props)}\n")
        for i in range(0, len(props), 8):
            f.write(", ".join(f"{x:.16e}" for x in props[i:i+8])+"\n")


def call(props, strain, temperature, *, start=None, initial_K=None, nstate=None,
         ntens=6, expect_error=False, ndi=3, nshr=3, name_length=80,
         jstep=(1, 1, 0, 0), kinc=1, dtime=1.0, cutback=False, pnewdt=1.0,
         incremental=False):
    """Pass engineering end strain (or raw DSTRAN if incremental) and temperature in K."""
    library = os.environ.get("HCP_LIBRARY")
    if not library:
        raise ValueError("Set HCP_LIBRARY to the built shared object")
    lib = ct.CDLL(str(Path(library).resolve(strict=True)))
    umat = lib.umat_
    real = ct.POINTER(ct.c_double)
    integer = ct.POINTER(ct.c_int32)
    umat.argtypes = ([real]*18 + [ct.c_char_p] + [integer]*4 + [real, integer]
                     + [real]*6 + [integer]*6 + [ct.c_size_t])
    umat.restype = None

    def ptr(a):
        return a.ctypes.data_as(real)

    def scalar(x):
        return ct.byref(ct.c_double(x))

    def number(x):
        return ct.byref(ct.c_int32(x))

    props = np.ascontiguousarray(props, dtype=float).reshape(-1)
    if len(jstep) != 4:
        raise ValueError("JSTEP requires four integers")
    if nstate is None:
        nstate = state_size(props)
    if initial_K is None:
        initial_K = temperature
    if start is None:
        start = np.zeros(6)
    start = np.ascontiguousarray(start, dtype=float).reshape(6)
    inc = np.ascontiguousarray(strain if incremental else strain-start, dtype=float).reshape(6)
    # Finite, distinct sentinels detect writes even to scalar output channels.
    outputs = [np.full(n, -9812.25-i) for i, n in enumerate((6, nstate, 36, 1, 1, 1, 1, 6, 6, 1))]
    saved = [a.copy() for a in outputs]
    stress, state, tangent, energy, spd, scd, rpl, dsdT, drplde, drpldt = outputs
    step = ct.c_double(pnewdt)
    scratch = np.zeros(9)
    identity = np.eye(3)
    flags = (ct.c_int32*4)(*jstep)
    umat(ptr(stress), ptr(state) if nstate else None, *map(ptr, outputs[2:]),
         ptr(start), ptr(inc), ptr(scratch), scalar(dtime), scalar(initial_K),
         scalar(temperature-initial_K), ptr(scratch), ptr(scratch), b"HCP".ljust(80),
         number(ndi), number(nshr), number(ntens), number(nstate), ptr(props),
         number(len(props)), ptr(scratch), ptr(identity), ct.byref(step), scalar(1),
         ptr(identity), ptr(identity), number(1), number(1), number(1), number(1),
         flags, number(kinc), name_length)
    if expect_error or cutback:
        assert step.value == (min(pnewdt, 0.5) if cutback else 0.)
        for x, old in zip(outputs, saved):
            np.testing.assert_array_equal(x, old)
        return
    if step.value != pnewdt or np.array_equal(tangent, saved[2]):
        raise ValueError("UMAT rejected this input. See stderr.")
    tangent = tangent.reshape((6, 6), order="F")
    if not kinc or jstep[3] or not dtime:
        for i, (x, old) in enumerate(zip(outputs, saved)):
            if i != 2:
                np.testing.assert_array_equal(x, old)
        return tangent
    if np.any(np.concatenate((spd, scd, rpl, drplde, drpldt)) != 0.):
        raise ValueError("Nonzero dissipation or heat channel")
    if props[2] == 2:
        return stress, tangent, dsdT, energy[0], None, None
    data = state.reshape(-1, 6+21*int(props[2]))
    mean = data[:, :6]
    second = None
    if props[2]:
        second = np.zeros((len(mean), 6, 6))
        second[:, upper[0], upper[1]] = data[:, 6:]
        second[:, upper[1], upper[0]] = data[:, 6:]
    return stress, tangent, dsdT, energy[0], mean, second
