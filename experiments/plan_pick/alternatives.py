"""Plan alternatives of the SlugTrails sections by captured room, all of plan_search's answers, against the reference. Writes cand.pkl.
Env FJ: folder of ../false_joins (shared.py, truth.py) with every section's 150 images matched against every other section's."""
import os,sys,re,json,pickle; from pathlib import Path; import numpy as np
W=str(Path(__file__).resolve().parents[2]); FJ=os.environ['FJ']; sys.path.insert(0,W+'/src')
from floorsplat import placement as pl; from floorsplat.schemas import Plan,Room; from floorsplat.colmap import model as cm
src=open(W+'/experiments/slugtrails/plan.py').read(); B=eval(re.search(r"^B=(\{.*?\n?.*?\))\}\nF,p=",src,re.S|re.M).group(1)+'}')
T=pickle.load(open(FJ+'/truth.pkl','rb')); size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3]))); out={}
org=pl.plan_search; box={}
def spy(*a,**k): f=org(*a,**k); box['f']=f; return f
pl.plan_search=spy
for k,F in (('BE','BE_2'),('E2','E2_2')):
    plan=Plan([Room(i,[(a,b),(c,b),(c,d),(a,d)]) for i,(a,b,c,d) in B[F][0].items()])
    for d in sorted(Path(FJ,F+'_walk/p/sections').iterdir()):
        n=f'{k}.{d.name}'; x=d/'data_clean/sparse/0'; x=x if x.exists() else d/'data/sparse/0'; m=cm.read_model(x)
        M,rec=pl.room_hint_model(m,plan,B[F][1][d.name],size_free=True); f=box['f']; b=f[0]; Mt,C,R,p,Rg,e,rot=T[n]
        good=e<1; Q=M[:3,:3]/size(M); base=pl.rot_z(-b['yaw'])[:3,:3]@Q; s0=size(M)/b['size']      # undo the best placement: model -> level metric frame
        L=[]
        for c in f:
            X=np.eye(4); X[:3,:3]=c['size']*s0*pl.rot_z(c['yaw'])[:3,:3]@base; X[:2,3]=c['t']; X[2,3]=M[2,3]
            q=C@X[:3,:3].T+X[:3,3]; er=float(np.median(np.linalg.norm((q-p)[:,:2],axis=1)[good])); from scipy.spatial.transform import Rotation as Ro
            an=float(np.degrees(Ro.from_matrix((Mt[:3,:3]/size(Mt)).T@X[:3,:3]/size(X)).magnitude())); L.append(dict(X=X,err=er,rot=an,score=c['score'],size=size(X)/size(Mt)))
        assert np.allclose(L[0]['X'],M,atol=1e-3),(L[0]['X'],M)
        out[n]=dict(L=L,amb=rec['ambiguous'],poor=bool(rec.get('poor_fit')))
        print(n,'ambiguous' if rec['ambiguous'] else '-','poor' if rec.get('poor_fit') else '-',' | '.join(f"{c['score']-L[0]['score']:+.2f} {c['err']:.1f}m {c['rot']:.0f}deg x{c['size']:.2f}"+('  RIGHT' if c['err']<2 and c['rot']<10 else '') for c in L[:12]),flush=True)
pickle.dump(out,open('cand.pkl','wb'))
