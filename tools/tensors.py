"""Convert mechanical observables to Mandel12 (11 22 33 12 13 23)."""
import numpy as np

# A maps a source stress to Mandel12. The conjugate strain map is inverse(A).T.
UMAT = np.diag([1.]*3+[2**.5]*3)
TWO_PHASE = np.eye(6)[[0,1,2,5,4,3]]
POLYCRYSTAL = np.eye(6)


def convert(source, destination, *, stress, strain, stiffness, thermal, raw, covariance):
    """Transform both indices, preserving leading axes and stress power."""
    A = np.linalg.solve(destination, source)
    return dict(stress=stress@A.T, strain=strain@np.linalg.inv(A),
                stiffness=A@stiffness@A.T, thermal=thermal@A.T,
                raw=A@raw@A.T, covariance=A@covariance@A.T)
