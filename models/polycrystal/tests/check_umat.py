"""Black-box checks through the same shared-library symbol used in the demo."""
from point import call, random_grains, properties, write_card, state_size
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

def close(a, b, tol=3e-11):
    error = np.linalg.norm(a-b)/max(1., np.linalg.norm(b))
    if not error < tol:
        raise AssertionError(f"error {error} exceeds {tol}")
    return error

zero = np.zeros(6)
e = np.array([.001, -.0002, -.0004, .0008, .0012, -.0006])
single = np.array([[1., 1., 0., 0., 0.]])
p = properties(single)
L = 100.*np.array([[1624,920,690,0,0,0],[920,1624,690,0,0,0],
                   [690,690,1807,0,0,0],[0,0,0,352,0,0],
                   [0,0,0,0,467,0],[0,0,0,0,0,467]])
s, J, d, energy, means, second = call(p, e, 298)
close(J,L)
close(s, L@e)
close(energy, .5*s@e)
close(means[0], s)
close(second[0], np.outer(s,s))
# Rotating the crystal c-axis onto axis 1 must put c33 in entry 11.
rotated = properties(np.array([[1,1,0,1,0]]))
close(call(rotated,e,298)[1][0,0],180700.)
for metal, maximum, c33 in [(1,923,180700.),(2,1073,164800.),(3,298,196900.)]:
    card = properties(single, metal=metal)
    close(call(card, e, 298)[1][2,2], c33)
    for K in (4,maximum):
        assert np.linalg.eigvalsh(call(card,e,K)[1]).min()>0
        multi = properties(random_grains(40),metal=metal,axes=(1,.5,2))
        assert np.linalg.eigvalsh(call(multi,e,K)[1]).min()>0
    close(call(card,e,48)[1], .5*(call(card,e,23)[1]+call(card,e,73)[1]))
print("PASS  single-crystal stresses, shear, rotation, energy, Ti/Zr/Hf and endpoints")

grains = random_grains(24)
grains[:,0] = np.arange(1,25)
p = properties(grains, axes=(1,.45,1.8),frame=(1,2,-1,3))
s,J,d,energy,means,second = call(p,e,612,start=e*.7,initial_K=298)
close(s,J@e)
close(means.T@(grains[:,0]/grains[:,0].sum()),s)
close(J,J.T)
close(call(p,e,612,start=e,initial_K=298)[0],s)
close(call(p,zero,612,initial_K=298)[0],zero)
cov = second - means[:,:,None]*means[:,None,:]
assert np.linalg.eigvalsh(cov).min() > -1e-8
assert cov[:,0,0].mean()>0.1
h = 1.e-7
fd = np.column_stack([(call(p,e+h*v,612)[0]-call(p,e-h*v,612)[0])/(2*h) for v in np.eye(6)])
print("PASS  DDSDDE relative error %.3e" % close(fd,J,1e-8))
h = .002
fd = (call(p,e,612+h)[0]-call(p,e,612-h)[0])/(2*h)
print("PASS  DDSDDT error in MPa/K %.3e" % close(fd,d,1e-8))
small = p.copy()
small[2] = 0
close(call(small,e,612)[4],means)
with TemporaryDirectory() as folder:
    path = Path(folder)/"material.inp"
    write_card(path,p)
    raw = path.read_text().splitlines()
    assert int(raw[2])==state_size(p)
    close(np.fromstring(",".join(raw[4:]),sep=","),p)
print("PASS  unequal weights, STATEV packing, covariance, card and temperature-only changes")
print("Expect five diagnostic messages for intentional bad inputs.",flush=True)
call(p,e,1000,expect_error=True)
call(p,e,298,nstate=1,expect_error=True)
call(p,e,298,ntens=4,expect_error=True)
bad=p.copy()
bad[10]=-1
call(bad,e,298,expect_error=True)
bad=p.copy()
bad[11:15]=0
call(bad,e,298,expect_error=True)
print("PASS  invalid inputs rejected without committing output")
