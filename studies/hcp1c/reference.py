"""Full-mode HCP1A predictions and independent numerical controls."""
import numpy as np

from model import (DIRECTIONS, LOADS, axial, constants, point, population,
                   rotate, rotation, stiffness)
from moments import check, pool


def response(grains, K, ratio, load, order=12):
    w = grains[:, 0]/grains[:, 0].sum()
    props = point.properties(grains, axes=(1., 1., ratio), mode=1, order=order)
    if load in DIRECTIONS:
        C = point.call(props, np.zeros(6), K)[1]
        target = 100*axial(DIRECTIONS[load])[0]
        e = np.linalg.solve(C, target)
    else:
        e = LOADS[load]
    s, C, _, energy, means, raw = point.call(props, e, K)
    cov = raw - means[:, :, None]*means[:, None, :]
    mu, second, within, between = pool(w, means, raw, cov)
    total = second-np.outer(s, s)
    errors = {}
    scale = s@s
    if load in DIRECTIONS:
        check(errors, "target", s-target, 100.)
    check(errors, "class_mean", s-mu, np.sqrt(scale))
    check(errors, "total", total-within-between, scale)
    check(errors, "macro_work", .5*e@s-energy, energy)
    for mat in (cov, within, between, total):
        check(errors, "psd", min(0., np.linalg.eigvalsh(mat).min()), scale, 1e-12)
    return dict(C=C, stress=s, strain=e, energy=energy, raw=second, cov=total, errors=errors,
                **{"class": dict(keys=np.arange(len(w)), volume=w, mean=means, raw=raw,
                                 cov=cov, within=within, between=between)})


def verify():
    results, controls = {}, {}
    for K in (298, 773):
        C = stiffness(constants(K))
        # Independent tabular values from the Ti rows, in GPa here only.
        expected = {298: [162.4, 92., 69., 180.7, 35.2, 46.7],
                    773: [136.8, 98.6, 68.8, 162.7, 19.1, 37.]}[K]
        check(controls, "table", C[[0,0,0,2,3,4], [0,1,2,2,3,4]]/1000-expected, 180.)
        # Independent Mandel rotation inside the compiled law.
        for row in np.vstack((population(), population(True))):
            a = response(row[None, :], K, 1., "MIX")
            check(controls, "single", a["C"]-rotate(C, rotation(row[1:])), np.max(C))
            check(controls, "single_cov", a["cov"], a["stress"]@a["stress"])
        for r in (1., .2):
            u = response(point.uniform_axes(24), K, r, "T3")
            modulus = .1/u["strain"][2]
            expected = {(298,1.):114.701405, (298,.2):115.154047,
                        (773,1.):82.089577, (773,.2):83.474861}
            np.testing.assert_allclose(modulus, expected[K, r], atol=5.1e-7, rtol=0)
            controls[f"uniform_{K}_{r:g}_GPa"] = modulus
            for family in ("ti", "classes"):
                grains = population(family == "classes")
                for load in (("E33", "MIX", *DIRECTIONS) if family == "ti" else ("E33",)):
                    base = response(grains, K, r, load)
                    results[family, K, r, load] = base
                    high = response(grains, K, r, load, 20)
                    reverse = response(grains[::-1], K, r, load)
                    for tag, alt in (("order20", high), ("reorder", reverse)):
                        check(controls, tag+"_C", alt["C"]-base["C"], np.max(base["C"]))
                        check(controls, tag+"_cov", alt["cov"]-base["cov"], base["stress"]@base["stress"])
                        for field in ("mean", "raw"):
                            x = alt["class"][field]
                            y = base["class"][field]
                            check(controls, tag+"_"+field,
                                  (x[::-1] if tag == "reorder" else x)-y, np.max(abs(y)))
                        p = axial(DIRECTIONS.get(load, [0, 0, 1]))[1]
                        delta = abs(np.sqrt(p@alt["cov"]@p)-np.sqrt(p@base["cov"]@p))
                        key = tag+"_absolute_SD_MPa"
                        controls[key] = max(controls.get(key, 0), delta)
    return results, controls
