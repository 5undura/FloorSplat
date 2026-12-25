"""True overlaps with the error a right plan placement may have: does the share of matching pairs stay high? Wrong shifts for comparison."""
import sys,pickle; import numpy as np; import at_alternatives as p; from at_alternatives import FJ,T,size
from floorsplat.placement import rot_z
rad,ang=float(sys.argv[1]),float(sys.argv[2]); rng=np.random.default_rng(0)
for a,b in (('BE.a','BE.b'),('E2.b','E2.f'),('v13d','v13e'),('v17b','v17c'),('v19a','v19e')):
    r=pickle.load(open(f'{FJ}/sh/res/{a}~{b}~d.pkl','rb')); ia={i:k for k,i in enumerate(p.tri(a)[0])}; ib={i:k for k,i in enumerate(p.tri(b)[0])}; X=np.zeros((len(ia),len(ib)),int)
    for i,j,n in r['tvg']: X[ia[i],ib[j]]=n
    p.N[a,b]=X; U=np.eye(4)
    if a[0]=='v':                                             # ADVIO: y up?
        from floorsplat.colmap import auto_place as ap,model as cm; Q=ap.section_frame(cm.read_model(f'{FJ}/w/p/sections/{a}/data/sparse/0'))[0]; U[:3,:3]=Q[:3,:3]/size(Q)@np.linalg.inv(T[a][0][:3,:3]/size(T[a][0]))
    Ma,Mb=U@T[a][0],U@T[b][0]; c=(T[b][1]@Mb[:3,:3].T+Mb[:3,3]).mean(0)
    for lab,L in (('off 0-0.5 m',(0,.5)),('0.5-1 m',(.5,1)),('1-2 m',(1,2)),('3-6 m',(3,6)),('6-15 m',(6,15)),('turned 180',(0,2))):
        lo,hi=L; V=[]
        for _ in range(60):
            k=rng.uniform(.85,1.1); G=np.eye(4); G[:3,:3]=k*rot_z(rng.uniform(-5,5) if lab[0]!='t' else 180+rng.uniform(-5,5))[:3,:3]; w=rng.uniform(0,2*np.pi)
            want=rng.uniform(lo,hi) if lab[0]!='t' else rng.uniform(0,2); G[:3,3]=c-G[:3,:3]@c+want*np.array([np.cos(w),np.sin(w),0]); x,g,_=p.ev(a,Ma,b,G@Mb,rad,ang); V.append((x,g))
        V=np.array(V); k=V[:,0]>=20; q=V[k,1]/V[k,0] if k.any() else np.array([np.nan]); print(a,b,f'{lab:12s} {k.sum():2d}/60 predict 20+ pairs; share that matches: min {q.min():.2f} 10% {np.quantile(q,.1):.2f} median {np.median(q):.2f} max {q.max():.2f}; under 0.25: {(q<.25).sum()} under 0.5: {(q<.5).sum()}')
