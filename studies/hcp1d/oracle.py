"""Independent m=2 check for P00. Tabulated Ti and periodic modulo assembly."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation


def solve(plan, bc):
    # Physical stress and engineering strain. 773 K stiffness table, MPa.
    C = 1000*np.array([[136.8,98.6,68.8,0,0,0],[98.6,136.8,68.8,0,0,0],
                       [68.8,68.8,162.7,0,0,0],[0,0,0,19.1,0,0],
                       [0,0,0,0,37.,0],[0,0,0,0,0,37.]])
    ij = np.array([[0,3,4],[3,1,5],[4,5,2]])
    R = Rotation.from_quat(np.array(plan["texture"])[:,[2,3,4,1]]).as_matrix()
    C4 = C[ij[:,:,None,None],ij]
    G = np.einsum("gia,gjb,gkc,gld,abcd->gijkl",R,R,R,R,C4,optimize=True)
    idx = [0,4,8,1,2,5]
    G = G.reshape(64,9,9)[:,idx][:,:,idx]
    n = 8
    edge = np.array([1.,1.,.2])/(n*np.cbrt(.2))
    def grid(k):
        return np.indices((k,k,k)).reshape(3,-1)[::-1].T
    nodes, origins, corner = grid(n+1), grid(n), grid(2)
    signs = 2*corner-1
    B = np.zeros((8,6,24))
    for m, xi in enumerate(signs/np.sqrt(3)):
        for i in range(3):
            gradients = (signs[:,i]/edge[i])*np.prod(np.delete((1+signs*xi)/2,i,axis=1),axis=1)
            for j in range(3):
                B[m,ij[i,j],j::3] += gradients
    tr = B[:,:3].sum(axis=1)
    B[:,:3] += ((tr.mean(axis=0)-tr)/3)[:,None]
    g = (origins//2)@[1,4,16]
    labels = (origins[:,None]+corner)@[1,9,81]
    if bc == "periodic":
        mapping = nodes%8@[1,8,64]
        free = np.arange(3,3*8**3)
    else:
        assert bc == "affine"
        mapping = np.arange(len(nodes))
        free = np.flatnonzero(np.repeat(((nodes>0)&(nodes<8)).all(axis=1),3))
    dofs = (3*mapping[labels,None]+np.arange(3)).reshape(-1,24)
    # Unit macro strains plus zero-mean compatible strain fluctuations.
    weight = np.prod(edge)/8
    K = np.einsum("qia,gij,qjb->gab",B,G,B,optimize=True)*weight
    k = coo_matrix((K[g].ravel(), (np.repeat(dofs,24,axis=1).ravel(),
                                   np.tile(dofs,(1,24)).ravel()))).tocsc()
    rhs = np.zeros((k.shape[0],6))
    np.add.at(rhs,dofs,-weight*(B.sum(axis=0).T@G[g]))
    w = np.zeros_like(rhs)
    w[free] = splu(k[free][:,free]).solve(rhs[free])
    assert np.max(abs((k@w-rhs)[free])) < 1.e-8
    E = np.eye(6)+np.einsum('qia,eaj->eqij',B,w[dofs])
    np.testing.assert_allclose(E.mean(axis=(0,1)),np.eye(6),atol=1e-12)
    S = G[g,None]@E
    M = S.mean(axis=(0,1))
    np.testing.assert_allclose(M,M.T,atol=1e-8)
    np.testing.assert_allclose(M,(E.swapaxes(2,3)@S).mean(axis=(0,1)),atol=1e-8)
    e = np.linalg.solve(M, [0,0,100,0,0,0])
    sig = S@e
    return dict(C=M.tolist(), E_GPa=.1/e[2], SD_MPa=sig[:,:,2].std(),
                covariance=np.cov(sig.reshape(-1,6).T,bias=True).tolist())


if __name__=="__main__":
    p = json.loads(Path(sys.argv[1]).read_text())
    data = {bc:solve(p,bc) for bc in ("affine","periodic")}
    assert np.linalg.eigvalsh(np.subtract(data["affine"]["C"],data["periodic"]["C"])).min()>0
    print(json.dumps(data,indent=2))
