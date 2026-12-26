"""A folded section piece by piece: which images fit the reference together, and which part of it a join is right for.
Run in the work folder after heldout.py. args: folded section, sections joined to it"""
import pickle,sys,numpy as np
from floorsplat.colmap import rigid_align as ra
T=pickle.load(open('truth.pkl','rb')); M,C,R,p,Rg,e,rot=T[sys.argv[1]]
def fit(I):
    s,Q,t=ra.umeyama(C[I],p[I]); return s,Q,t
n=len(C); print('path ref',np.linalg.norm(np.diff(p,axis=0),axis=1).sum().round(1))
W=[]
for k in range(0,n,50):
    I=np.arange(k,min(n,k+50)); s,Q,t=fit(I); r=np.linalg.norm(s*C[I]@Q.T+t-p[I],axis=1); E=np.linalg.norm(s*C@Q.T+t-p,axis=1)
    W.append((k,round(float(s),3),round(float(np.median(r)),2),int((E<1).sum()),[int(i) for i in np.nonzero(E<1)[0][[0,-1]]] if (E<1).any() else None))
for w in W: print(w)
for a,b in ((x,sys.argv[1]) for x in sys.argv[2:]):
    r=pickle.load(open(f'sh/res/{a}~{b}~d.pkl','rb')); MA=T[a][0]; X=MA@r['S']; q=C@X[:3,:3].T+X[:3,3]; d=np.linalg.norm(q-p,axis=1); g=np.nonzero(d<2)[0]
    print(a,b,'images within 2 m',len(g),(g[0],g[-1]) if len(g) else '','min',d.min().round(2),'median by 50:',[round(float(np.median(d[k:k+50])),1) for k in range(0,n,50)])
