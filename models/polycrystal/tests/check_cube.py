"""Independent unit-cube check. Reads only the specific example blocks below."""
from pathlib import Path
from itertools import product
import numpy as np
from point import call

deck=(Path(__file__).resolve().parents[1]/"examples/cube.inp").read_text().splitlines()

def block(key):
    i=next(i for i,line in enumerate(deck) if line.lower().startswith(key.lower()))
    records=[]
    for line in deck[i+1:]:
        if line.startswith("*"):
            break
        records.append([float(x) for x in line.split(",")])
    return records

p=np.concatenate(block("*User Material"))
nstate=int(block("*Depvar")[0][0])
K=298.
nodes=np.array(block("*Node,"))[:,1:]
assert np.array_equal(block("*Element,")[0][1:],np.arange(1,9))
signs=2*nodes-1
forces=np.zeros(24)
for node,dof,value in block("*Cload"):
    forces[int(3*(node-1)+dof-1)]=value
free=np.ones(24,dtype=bool)
for node,first,last in block("*Boundary"):
    free[int(3*(node-1)+first-1):int(3*(node-1)+last)]=False

# Linear brick on a unit cube, with engineering strain-displacement matrices.
B_list=[]
for xi in product([-1/np.sqrt(3),1/np.sqrt(3)],repeat=3):
    B=np.zeros((6,24))
    for i,s in enumerate(signs):
        # dN/dx = 2 dN/dxi on the unit cube. The Jacobian determinant is 1/8.
        dx,dy,dz=[s[j]*np.prod(np.delete(1+s*xi,j))/4 for j in range(3)]
        B[:,3*i:3*i+3]=[[dx,0,0],[0,dy,0],[0,0,dz],[dy,dx,0],[dz,0,dx],[0,dz,dy]]
    B_list.append(B)
J=call(p,np.zeros(6),K,nstate=nstate)[1]
stiffness=sum(B.T@J@B/8 for B in B_list)
u=np.zeros(24)
u[free]=np.linalg.solve(stiffness[np.ix_(free,free)],forces[free])
np.testing.assert_allclose(stiffness@u,forces,atol=1e-10)
for B in B_list:
    stress,_,_,_,means,_=call(p,B@u,K,nstate=nstate)
    np.testing.assert_allclose(stress,[0,0,100,0,0,0],atol=1e-10)
    np.testing.assert_allclose(means[:,2],[105.029313,93.2978427,97.4799529],atol=1e-6,rtol=0)
print("PASS  independent unit brick, 8 integration points, 3 weighted phases")
