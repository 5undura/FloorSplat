"""Registration error, size guess and tilt of every section against the reference."""
import sys; from gt import *
from floorsplat.colmap import auto_place as ap
names=[d.name for d in sorted(P.iterdir()) if (mdir(d.name)[0]/'images.bin').exists()]
X,n,r=handeye(names); print('hand-eye',n,'rms deg',round(np.degrees(r),2))
for a in names:
    m=cm.read_model(mdir(a)[0]); s,G,t,e,rot,C,p=fit(a,X); F,rec=ap.section_frame(m); f=np.cbrt(np.linalg.det(F[:3,:3]))
    tot=len(list((P/a/'frames').glob('*.jpg'))); K=[]
    q=np.array_split(np.arange(len(C)),4); path=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    for k in q:
        c,d=C[k]-C[k].mean(0),p[k]-p[k].mean(0); K.append(np.sqrt((d*d).sum()/(c*c).sum())/s)
    up=np.degrees(np.arccos(np.clip((F[:3,:3]/f)[2]@G.T@[0,1,0],-1,1)))
    print(a,f'{len(C)}/{tot} path {path:.0f} m err med {np.median(e):.2f} max {e.max():.2f} rot {np.median(rot):.1f} quarter {min(K):.2f}-{max(K):.2f} | size x{f/s:.2f} tilt {up:.1f} {rec["scale_from"]}',{k:v for k,v in rec.items() if k in("below","cam_height","free")},flush=True)
