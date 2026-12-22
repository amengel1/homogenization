"""Independent spherical benchmark and consistency checks via HCP_LIBRARY.
The analytic spherical benchmark is independent of the UMAT's shape integral
and iteration. The oblate and stress statistics checks test convergence and
consistency within this model. Neither comparison is experimental validation.
"""
import argparse
import numpy as np
from numpy.testing import assert_allclose
from point import call, properties, random_grains, uniform_axes

SPHERE = (1., 1., 1.)
OBLATE = (1., 1., .2)
LOAD = np.array([0., 0., 100., 0., 0., 0.])
STRAIN = np.array([.001, -.0004, .0003, .0005, -.0007, .0004])


def spherical_reference(temp):
    """Uniform texture, spherical grains, isotropic medium, stiffness form.

    Project the single-crystal stiffness residual onto the volumetric and
    deviatoric subspaces. These projections are invariant under rotations.
    Hence a single crystal suffices for the isotropic orientation average.
    """
    # Ti, Fisher and Renken Table IV. Entries in units of 100 MPa.
    a, c, h, g, f = {298: (1624, 1807, 467, 352, 690),
                      773: (1368, 1627, 370, 191, 688)}[temp]
    b = a - 2*g
    crystal = 100.*np.array([[a,b,f,0,0,0], [b,a,f,0,0,0], [f,f,c,0,0,0],
                             [0,0,0,2*g,0,0], [0,0,0,0,2*h,0], [0,0,0,0,0,2*h]])
    v = np.array([1., 1., 1., 0., 0., 0.])
    vol = np.outer(v, v)/3
    dev = np.eye(6) - vol

    def project(matrix):
        return (matrix*vol).sum()/3, (matrix*dev).sum()/10

    bulk, shear = project(crystal)
    for _ in range(60):
        medium = 3*bulk*vol + 2*shear*dev
        # Spherical Hill polarization tensor in an isotropic medium.
        hill = (vol + 3*(bulk+2*shear)/(5*shear)*dev)/(3*bulk+4*shear)
        contrast = crystal - medium
        concentration = np.linalg.solve(np.eye(6) + hill@contrast, np.eye(6))
        dk, dg = project(contrast@concentration)
        if max(abs(dk), abs(dg)) < 1.e-9:
            scale = np.diag([1.]*3 + [2**-.5]*3)
            return scale@medium@scale
        bulk += dk
        shear += dg
    raise RuntimeError("Isotropic reference did not converge")


def tension(grains, temp, axes, order=12):
    """Return E3 in GPa and axial stress spreads in MPa for a 100 MPa test."""
    p = properties(grains, axes=axes, order=order)
    tangent = call(p, np.zeros(6), temp)[1]
    strain = np.linalg.solve(tangent, LOAD)
    stress, _, _, _, means, raw = call(p, strain, temp)
    w = grains[:, 0]/grains[:, 0].sum()
    assert_allclose(stress, LOAD, atol=1.e-9, rtol=0.)
    assert_allclose(w@means, LOAD, atol=1.e-9, rtol=0.)
    m = means[:, 2]
    between = w@((m-100.)**2)
    within = w@(raw[:, 2, 2]-m**2)
    if within < 0:
        raise AssertionError("Negative mean conditional variance")
    return np.array([.1/strain[2], np.sqrt(between), np.sqrt(within),
                     np.sqrt(between + within)]), tangent


def check_texture(temp, seeds):
    reference = spherical_reference(temp)
    print(f"Ti {temp} K    E3 (GPa)    between    within    total (MPa)")
    for name, axes in (("sphere", SPHERE), ("oblate", OBLATE)):
        coarse, _ = tension(uniform_axes(16), temp, axes)
        fine, tangent = tension(uniform_axes(24), temp, axes)
        assert_allclose(coarse, fine, rtol=1.e-8, atol=1.e-9)
        print(f"{name:10s}", *(f"{x:10.6f}" for x in fine))
        if axes == SPHERE:
            err = np.linalg.norm(tangent-reference)/np.linalg.norm(reference)
            if not err < 1.e-10:
                raise AssertionError(f"Isotropic stiffness error {err}")
            print(f"Relative stiffness error against spherical reference {err:.3e}")
    if seeds:
        paired = []
        for seed in range(seeds):
            grains = random_grains(500, seed)
            sphere, _ = tension(grains, temp, SPHERE)
            oblate, _ = tension(grains, temp, OBLATE)
            paired.append([sphere[0], 100*(oblate[0]/sphere[0]-1),
                           100*(1-oblate[1]/sphere[1])])
        print(f"Paired 500-orientation tests, seeds 0 through {seeds-1}")
        for label, data in zip(("Sphere E3 (GPa)", "E3 increase (%)",
                                "Between-orientation SD reduction (%)"), np.array(paired).T):
            print(f"  {label}   {data.min():.5f} to {data.max():.5f}")


def check_rotation():
    """Cycle axes 1 -> 2 -> 3 -> 1. Physical shears change their slots.

    Turn the grains, shape and loads together. Test all 21 moment entries
    per orientation through the packed UMAT interface.
    """
    grains = random_grains(19)
    grains[:, 0] = np.arange(1, 20)
    frame = np.array([1., 2., -1., 3.])
    # Left multiplication by the scalar-first quaternion (1,1,1,1)/2.
    turn = .5*np.array([[1,-1,-1,-1], [1,1,-1,1], [1,1,1,-1], [1,-1,1,1]])
    rotated = grains.copy()
    rotated[:, 1:] = grains[:, 1:]@turn.T
    perm = [2, 0, 1, 4, 5, 3]
    axes = (2., 1., .5)
    p = properties(grains, axes=axes, frame=frame)
    q = properties(rotated, axes=axes, frame=turn@frame)
    s, j, d, energy, means, raw = call(p, STRAIN, 612.)
    other = call(q, STRAIN[perm], 612.)
    expected = (s[perm], j[np.ix_(perm, perm)], d[perm], energy,
                means[:, perm], raw[:, perm, :][:, :, perm])
    for actual, target in zip(other, expected):
        assert_allclose(actual, target, rtol=1.e-10, atol=2.e-9)
    print("PASS  rotation of mixed shear, shape, tangent and all phase moments")


def check_temperature_knots():
    """Check the documented right derivative, or left at the final knot."""
    for metal, upper in [(1, 923), (2, 1073), (3, 298)]:
        p = properties(random_grains(17), metal=metal, axes=OBLATE)
        for temp in sorted({4, 123, 298, upper}):
            h = -.02 if temp == upper else .02
            stress, _, slope, *_ = call(p, STRAIN, temp)
            s1 = call(p, STRAIN, temp+h)[0]
            s2 = call(p, STRAIN, temp+2*h)[0]
            fd = (-3*stress + 4*s1 - s2)/(2*h)
            assert_allclose(fd, slope, rtol=1.e-6, atol=2.e-9)
    print("PASS  one-sided temperature tangents at selected knots in Ti, Zr and Hf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10, help="0 skips the sampling study")
    args = parser.parse_args()
    if args.seeds < 0:
        parser.error("Use a nonnegative seed count")
    check_rotation()
    check_temperature_knots()
    for temperature in (298, 773):
        check_texture(temperature, args.seeds)
    print("All additional HCP checks passed.")
