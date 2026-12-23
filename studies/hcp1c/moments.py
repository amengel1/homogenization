"""Physical quadrature and law of total covariance in host order."""
import numpy as np

from model import constants, rotate, stiffness, tensor

TOL = 2.e-9


def check(errors, name, difference, scale, tol=TOL):
    error = float(np.max(np.abs(difference))/scale)
    if not error <= tol:
        raise ValueError(f"{name}: {error:g} exceeds {tol:g}")
    errors[name] = max(errors.get(name, 0.), error)


def moments(s, v):
    volume = v.sum()
    w = v/volume
    mean = w @ s
    dev = s-mean
    return volume, mean, (s.T*w) @ s, (dev.T*w) @ dev


def pool(w, mean, raw, cov):
    mu = w@mean
    within = np.einsum("i,ijk->jk", w, cov)
    between = ((mean-mu).T*w) @ (mean-mu)
    return mu, np.einsum("i,ijk->jk", w, raw), within, between


def grouped(s, v, labels):
    order = labels.argsort(kind="stable")
    indices = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    return tuple(map(np.array, zip(*(moments(s[i], v[i]) for i in indices))))


def stats(s, v, grain, classes, errors):
    assert np.all(v > 0)
    V, mu, raw, cov = moments(s, v)
    scale = max(1., float(mu@mu))
    result = dict(volume=V, stress=mu, raw=raw, cov=cov)
    check(errors, "raw", raw-np.outer(mu, mu)-cov, scale)
    for tag, ids in (("grain", grain), ("class", classes[grain])):
        # Compact even a homogeneous control made entirely from orientation 4.
        keys, labels = np.unique(ids, return_inverse=True)
        vol, a, b, c = grouped(s, v, labels)
        h, r, within, between = pool(vol/V, a, b, c)
        check(errors, "first_"+tag, h-mu, np.sqrt(scale))
        check(errors, "second_"+tag, r-raw, scale)
        check(errors, "total_"+tag, cov-within-between, scale)
        check(errors, "raw", b-a[:, :, None]*a[:, None, :]-c, scale)
        for mat in (c, cov, within, between):
            check(errors, "psd", min(0., np.linalg.eigvalsh(mat).min()), scale, 1e-12)
        result[tag] = dict(keys=keys, volume=vol, mean=a, raw=b, cov=c,
                           within=within, between=between)
    return result


def quadrature(cell):
    xyz, _, conn, gid, edge = cell.mesh()
    signs = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                      [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
    pos = xyz[conn[:, :1]] + .5*edge*(1+signs/np.sqrt(3))
    return pos.reshape(-1, 3), np.repeat(gid, 8), np.prod(edge)/8


def summarize(cell, strain, fields, errors):
    """Columns are v, six projected strains, six physical stresses."""
    v, e, s = fields[:, 0], fields[:, 1:7], fields[:, 7:]
    ids = cell.classes()
    grain = np.repeat(cell.mesh()[3], 8)
    out = stats(s, v, grain, ids, errors)
    V = out["volume"]
    check(errors, "volume", V-1, 1)
    check(errors, "fractions", out["grain"]["volume"]/V-1/len(ids), 1/len(ids))
    mean_e = v @ e / V
    check(errors, "strain", mean_e-strain, np.linalg.norm(strain))
    energy = .5*v @ np.einsum("ij,ij->i", e, s)/V
    assert energy > 0
    check(errors, "macro_work", .5*strain@out["stress"]-energy, energy)
    C = stiffness(constants(cell.K))
    tangents = np.array([rotate(C, R) for R in cell.rotations()])
    # A pointwise test of the section assignments, rotation and shear mapping.
    predicted = np.empty_like(s)
    order = grain.argsort(kind="stable").reshape(len(ids), -1)
    predicted[order] = e[order] @ tangents[ids].transpose(0, 2, 1)
    check(errors, "local_law", s-predicted, np.max(abs(s)))
    if cell.family in ("homogeneous", "layers"):
        check(errors, "affine_patch", e-strain, np.linalg.norm(strain))
        check(errors, "patch_stress", s[order]-(tangents[ids]@strain)[:, None], np.max(abs(s)))
    out.update(strain=strain, mean_strain=mean_e, energy=energy, errors=errors)
    return out


def independent(cell, strain):
    """Dense NumPy B-bar assembly for the eight-brick heterogeneous control."""
    xyz, boundary, conn, gid, edge = cell.mesh()
    assert cell.family == "ortho" and cell.m == 1
    K = np.zeros((xyz.size, xyz.size))
    C = stiffness(constants(cell.K))
    for nodes, R in zip(conn, cell.rotations()[gid]):
        signs = 2*(xyz[nodes]-xyz[nodes[0]])/edge-1
        B = np.zeros((8, 6, 24))
        for j, xi in enumerate(signs/np.sqrt(3)):
            for i, a in enumerate(signs):
                x, y, z = (a*np.prod(1+a*xi)/(1+a*xi)/edge)/4
                B[j, :, 3*i:3*i+3] = [[x,0,0],[0,y,0],[0,0,z],[y,x,0],[z,0,x],[0,z,y]]
        trace = B[:, :3].sum(axis=1)
        B[:, :3] += ((trace.mean(axis=0)-trace)/3)[:, None]
        dofs = (3*nodes[:, None]+np.arange(3)).ravel()
        K[np.ix_(dofs, dofs)] += np.prod(edge)/8*sum(b.T@rotate(C, R)@b for b in B)
    u = (xyz@tensor(strain, True)).ravel()
    free = np.repeat(~boundary, 3)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], -K[free][:, ~free]@u[~free])
    return u.reshape(-1, 3), (K@u).reshape(-1, 3)


def superpose(fields, strain):
    return np.column_stack([fields[0][:, 0],
                            sum(a*f[:, 1:] for a, f in zip(strain/.001, fields, strict=True))])
