"""Physical invariants using decoded UMAT values and independent tensor rotations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose
from point import call, load_grains, properties, random_grains, write_card

strain = np.array([.001, -.0002, -.0004, .0008, .0012, -.0006])
axes = (2., 1., .5)
frame = np.array([1., 2., -1., 3.])
grains = random_grains(9, 471)
grains[:, 0] = np.arange(1, 10)
props = properties(grains, axes, frame=frame)
D = np.diag([1.]*3+[2**-.5]*3)
H = np.linalg.inv(D)


def close(x, y):
    assert_allclose(x, y, rtol=1e-10, atol=2e-9)


def rotation(q):
    """Columns are rotated physical stress bases, including both shear entries."""
    w,x,y,z = q/np.linalg.norm(q)
    U = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    pairs = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
    columns = []
    for i,j in pairs:
        A = np.zeros((3,3))
        A[i,j] = A[j,i] = 1.
        B = U @ A @ U.T
        columns.append([B[k,l] for k,l in pairs])
    return np.array(columns).T


def check_bounds(metal, T):
    # Derive phase stiffness from a single aligned crystal. Rotate in physical
    # coordinates, then compare all eigenvalues in an orthonormal basis.
    aligned = np.array([[1.,1.,0.,0.,0.]])
    J0 = call(properties(aligned, metal=metal), strain, T)[1]
    rotations = np.array([rotation(q) for q in grains[:,1:]])
    L = H @ rotations @ J0 @ rotations.transpose(0,2,1) @ H
    S = np.linalg.inv(L)
    w = grains[:,0]/grains[:,0].sum()
    p = properties(grains, axes, metal=metal, frame=frame)
    s,J,_,energy,means,raw = call(p, strain, T)
    effective = H @ J @ H
    voigt = np.einsum("r,rij->ij", w,L)
    reuss = np.linalg.inv(np.einsum("r,rij->ij", w,S))
    margins = [np.linalg.eigvalsh(diff).min() for diff in (voigt-effective,effective-reuss)]
    assert min(margins) >= -1.e-11*np.linalg.norm(voigt)
    close(w @ means, s)
    close(np.einsum("r,rij,rj->i", w,S,means@H), D@strain)
    close(np.einsum("r,rij,rij", w,S,H@raw@H), 2*energy)
    covariance = raw - means[:,:,None]*means[:,None,:]
    close(covariance, covariance.transpose(0,2,1))
    assert np.linalg.eigvalsh(covariance).min() >= -1.e-12*(s@s)
    within = np.einsum("r,rij->ij",w,covariance)
    between = (means-s).T @ (w[:,None]*(means-s))
    close(within+between, np.einsum("r,rij->ij",w,raw)-np.outer(s,s))
    print(f"Metal {metal} minimum tensor margins (MPa)", *margins)


def check_frames():
    s,J,d,energy,m,r = call(props, strain, 612.)
    q = np.array([2.,-1.,3.,4.])/np.sqrt(30.)
    w,x,y,z = q
    turn = np.array([[w,-x,-y,-z],[x,w,-z,y],[y,z,w,-x],[z,-y,x,w]])
    other = grains.copy()
    other[:,1:] = grains[:,1:] @ turn.T
    card = properties(other, axes, frame=turn@frame)
    R = rotation(q)
    rotated = call(card, np.linalg.solve(R.T, strain), 612.)
    for actual, target in zip(rotated,(R@s, R@J@R.T, R@d, energy, m@R.T, R@r@R.T)):
        close(actual, target)
    # Negative quaternions, permutation, splitting and global scaling.
    split = np.vstack((grains[::-1], grains[0]))
    split[-2:,0] *= [.3,.7]
    split[:,1:] *= -1
    card = properties(split, np.multiply(axes, 7), frame=-frame)
    result = call(card, strain, 612.)
    for a,b in zip(result, (s,J,d,energy,np.vstack((m[::-1],m[0])),np.concatenate((r[::-1],r[:1])))):
        close(a,b)
    common = np.repeat(grains[:1], 4, axis=0)
    resp = call(properties(common, axes), strain, 612.)
    close(resp[1], call(properties(grains[:1]), strain, 612.)[1])
    close(resp[4], np.tile(resp[0],(4,1)))
    close(resp[5], np.tile(np.outer(resp[0],resp[0]),(4,1,1)))


def check_overflow():
    # Binary64 range probes only. These loads have no physical meaning.
    weighted = load_grains(Path(__file__).resolve().parents[1]/"examples/weighted.csv")
    axial = np.eye(6)[0]
    for mode in (0,1,2):
        card = properties(weighted, mode=mode)
        ordinary = call(card, strain, 298.)
        call(card, axial*1e308, 298., start=axial*1e308, incremental=True, cutback=True)
        for advice in (1., .25):
            call(card, axial*1e200, 298., cutback=True, pnewdt=advice)
            if mode == 1:
                # First the adjoint exceeds range, then just the second
                # orientation's raw 11,11 moment exceeds range.
                for x in (1e150, 7.9e148):
                    call(card, axial*x, 298., cutback=True, pnewdt=advice)
        if mode != 1:
            large = call(card, axial*1e150, 298.)
            unit = call(card, axial, 298.)
            for i in (0,2,4):
                if large[i] is not None:
                    close(large[i]/1e150, unit[i])
            close(large[1], unit[1])
            close(large[3]/1e300, unit[3])
        else:
            # Finite moments whose squared convergence norm would overflow
            # or underflow must still obey the quadratic scaling law.
            ref = call(card, strain, 298.)[5]
            for factor in (1e100, 1e-100):
                scaled = call(card, strain*factor, 298.)[5]
                close(scaled/factor/factor, ref)
        for actual, expected in zip(call(card,strain,298.), ordinary):
            np.testing.assert_array_equal(actual, expected)
        call(card, axial*1e150, 999., expect_error=True, pnewdt=.25)
    print("PASS full and reduced overflow, smaller advice, rollback and retry")


def check_contract():
    reference = call(props, strain, 612.)
    for mode in (1,0,2):
        p = properties(grains, axes, frame=frame, mode=mode)
        response = call(p, strain, 612., start=strain, initial_K=298.)
        for a,b in zip(response[:4],reference[:4]):
            close(a,b)
        if mode == 2:
            assert response[4:] == (None,None)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"macro.inp"
                write_card(path,p)
                assert "*Depvar" not in path.read_text()
        else:
            close(response[4],reference[4])
        for query in [dict(kinc=0),dict(jstep=(2,1,0,1)),dict(dtime=0.)]:
            J = call(p, strain, 612., initial_K=298., **query)
            close(J,call(p,strain,298.)[1])
    for args in [dict(ndi=2),dict(nshr=1),dict(ntens=5),dict(name_length=79),
                 dict(jstep=(1,1,1,0)),dict(jstep=(1,1,1,1), kinc=0),
                 dict(dtime=-1),dict(dtime=np.nan),dict(kinc=-1),dict(nstate=0)]:
        call(props,strain,298.,expect_error=True,**args)
    for i,value in [(0,4),(1,3),(1,32.1),(2,3),(2,.5),(3,-1),(4,1.e-9),(5,np.inf),
                    (6,np.nan),(10,0),(10,np.inf),(11,np.nan),(12,np.inf)]:
        bad = props.copy()
        bad[i] = value
        call(bad,strain,298.,nstate=243,expect_error=True)
    for bad in (props[:-1],props[:10],np.zeros_like(props)):
        call(bad,strain,298.,nstate=243,expect_error=True)
    for a,b in ((3,5),(6,10),(11,15)):
        bad = props.copy()
        bad[a:b] = 0
        call(bad,strain,298.,expect_error=True)
    call(props, strain*np.nan, 298., expect_error=True)
    call(props, np.full(6,1e200), 298., cutback=True)
    for metal,maximum in [(1,923), (2,1073), (3,298)]:
        for temp in (3.99, maximum+.01, np.nan):
            call(properties(grains,metal=metal),strain,temp,expect_error=True)
    # ctypes releases the GIL for calls through CDLL.
    cases = [(properties(grains, mode=i%3), strain*(-1)**i, 298.+i*30) for i in range(6)]
    expected = [call(*case) for case in cases]
    with ThreadPoolExecutor(3) as pool:
        for i,result in enumerate(pool.map(lambda c: call(*c), cases*3)):
            for a,b in zip(result,expected[i%6]):
                np.testing.assert_array_equal(a,b)


if __name__ == "__main__":
    check_contract()
    check_overflow()
    check_frames()
    for metal,T in [(1,612.),(2,850.),(3,180.)]:
        check_bounds(metal,T)
    print("PASS queries, rollback, threads, full rotation, weights, bounds and phase statistics")
