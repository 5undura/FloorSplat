"""Size of the parts brought back against the rest, and how firmly the 3D points seen on both sides of the join hold it.

  python join_size.py <models before> <model after> <clip>.json <recording folder>      (SlugTrails, as in bring_back.py)

<model after> may still hold the added frames (g0/sparse in the work folder of bring_back.py): they are what bridges the join."""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "silent_fold"))
import check  # noqa: E402
from floorsplat.colmap import gather, model as cm  # noqa: E402


def um(C,p):
    x,y=C-C.mean(0),p-p.mean(0); U,D,V=np.linalg.svd(y.T@x); Z=np.diag([1,1,np.linalg.det(U@V)]); return (D*np.diag(Z)).sum()/(x**2).sum()

def hold(m):
    """for every cut between consecutive images: number of crossing points, and 1-sigma of log size of the later side (1 px noise)"""
    ims=sorted(m.images.values(),key=lambda i:gather.number(i.name)); at={im.id:k for k,im in enumerate(ims)}; n=len(ims)
    f=float(next(iter(m.cameras.values())).params[0]); R=np.array([i.R for i in ims]); T=np.array([i.t for i in ims]); C=np.array([i.center for i in ims])
    H=np.zeros((n-1,7,7)); N=np.zeros(n-1,int)
    for p in m.points.values():
        k=np.unique([at[i] for i in p.track[:,0].tolist() if i in at]); 
        if len(k)<2 or k[-1]-k[0]>400: continue
        q=np.einsum('nij,j->ni',R[k],p.xyz)+T[k]; z=q[:,2]
        if (z<=1e-6).any(): continue
        P=np.zeros((len(k),2,3)); P[:,0,0]=f/z; P[:,1,1]=f/z; P[:,0,2]=-f*q[:,0]/z**2; P[:,1,2]=-f*q[:,1]/z**2
        A=np.einsum('nij,njk->nik',P,R[k])                      # d residual / d point (world)
        AA=np.einsum('nji,njk->nik',A,A); cs=np.cumsum(AA,0); tot=cs[-1]
        # moving the later side by a similarity about c = moving the point the other way in those images
        for c in range(k[0],k[-1]):
            j=np.searchsorted(k,c,side='right'); B=tot-cs[j-1]; F=cs[j-1]; d=p.xyz-C[c]
            G=np.zeros((3,7)); G[:,:3]=np.eye(3); G[:,3:6]=np.array([[0,d[2],-d[1]],[-d[2],0,d[0]],[d[1],-d[0],0]]); G[:,6]=d
            try: K=B-B@np.linalg.solve(tot+1e-9*np.trace(tot)*np.eye(3),B)
            except np.linalg.LinAlgError: continue
            H[c]+=G.T@K@G; N[c]+=1
    sg=np.array([np.sqrt(np.linalg.inv(h+1e-12*np.trace(h)*np.eye(7))[6,6]) if x>=4 else np.inf for h,x in zip(H,N)])
    return [i.name for i in ims],N,sg


if __name__ == "__main__":
    old, new, *ref = sys.argv[1:]
    L = gather.names_of(gather.models_in(Path(old))[0][1])
    m = cm.read_model(Path(new))
    names, N, sg = hold(m)
    C = {i.name: i.center for i in m.images.values()}
    C = np.array([C[n] for n in names])
    p, _ = check.truth(types.SimpleNamespace(kind="slug", ref=ref), names)
    old = np.array([n in L for n in names])
    size = um(C[old], p[old])
    ends = [-1, *np.flatnonzero(old), len(names)]
    for a, b in zip(ends, ends[1:]):
        if b - a - 1 < gather.MIN_PART:
            continue
        r = np.arange(a + 1, b)
        for at in (a, b - 1):
            w = np.arange(max(0, at - 12), min(len(sg), at + 13))
            if 0 <= at < len(sg):
                print(f"{names[r[0]]} to {names[r[-1]]}: size {100 * (size / um(C[r], p[r]) - 1):+.1f}%, join at {names[at]}: "
                      f"fewest points {N[w].min()}, least firm {100 * sg[w].max():.2f}%")
