"""Cross-check Mandel12 conversions on a mixed shear load from the public ABI."""
from pathlib import Path
import sys
import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from tensors import convert, TWO_PHASE, UMAT, POLYCRYSTAL
from point import call, properties, random_grains

e = np.array([.001, -.0002, -.0004, .0008, .0012, -.0006])
s,J,d,W,m,r = call(properties(random_grains(7)),e,612.)
data = dict(stress=s, strain=e, stiffness=J, thermal=d, raw=r,
            covariance=r-m[:,:,None]*m[:,None,:])
for basis,order in [(TWO_PHASE,[0,1,2,5,4,3]), (POLYCRYSTAL,list(range(6)))]:
    result = convert(UMAT,basis,**data)
    scale = np.array([1,1,1,2**.5,2**.5,2**.5])
    assert_allclose(result["stress"],s[order]*scale)
    assert_allclose(result["strain"],e[order]/scale)
    assert_allclose(result["thermal"],d[order]*scale)
    assert_allclose(result["stress"] @ result["strain"],2*W)
    assert_allclose(result["stiffness"] @ result["strain"],result["stress"])
    for key in ("raw","covariance","stiffness"):
        assert_allclose(result[key],data[key][...,order,:][...,order]*np.outer(scale,scale))
    returned = convert(basis,UMAT,**result)
    for key in data:
        assert_allclose(returned[key],data[key],atol=1e-12)
