"""Simulated corridor with rooms: every section placed by its captured room alone, against the joined group placed at once.
args: seed, number of room videos (1 to 3), [noisy: 6 cm noise and a third stray points]. Prints one JSON line."""
import sys, types, json; from pathlib import Path; ROOT=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import numpy as np, test_layout_place as T
from floorsplat import placement as pl
from floorsplat.colmap import layout_place as lp, auto_place
seed=int(sys.argv[1]); NOISY='noisy' in sys.argv; rng=np.random.default_rng(seed); NS=types.SimpleNamespace
# rooms along the corridor, random widths, depths and doors
R=[];x=0
while x<20-3:
    w=min(20-x,rng.uniform(3.5,7)); w=20-x if 20-x-w<3.5 else w
    R.append((x,x+w,rng.uniform(3.5,7.5),x+rng.uniform(1.2,w-1.2))); x+=w
T.ROOMS[:]=R; P=T.scene(rng); st=rng.uniform(.96,1.04,2)       # the plan's own error: up to 4% per axis
def room(i,poly): return NS(id=i,name=i,floor=(np.array(poly,float)*st).tolist(),floor_z=0.,height=2.6)
rooms=[room('corr',[(0,0),(20,0),(20,2),(0,2)])]+[room(f'r{k}',[(a,2),(b,2),(b,2+d),(a,2+d)]) for k,(a,b,d,c) in enumerate(R)]
withdoors=seed%2; doors=[NS(id=f'd{k}',rooms=['corr',f'r{k}'],center=[r[3]*st[0],2*st[1],1.]) for k,r in enumerate(R)] if withdoors else []
plan=NS(rooms=rooms,doors=doors)
pick=sorted(rng.choice(len(R),min(int(sys.argv[2]),len(R)),replace=False)); S=[('corr',[(.8,1),(19.2,1),(.8,1)],'corr')]+[(f'r{k}',T.room_walk(k),f'r{k}') for k in pick]
I3=np.eye(3); parts=[]; one=[]
def err(M,C,truth): return float(np.median(np.linalg.norm((C@M[:3,:3].T+M[:3,3]-truth)[:,:2],axis=1)))
G=lp._sim(rng.uniform(0,360),rng.uniform(.75,1.3),rng.uniform(-9,9,2),np.zeros(2))      # group frame: unknown turn, size guess off
for n,way,rid in S:
    own=lp._sim(rng.uniform(0,360),rng.uniform(.75,1.3),(0,0),np.zeros(2))
    m=T.film(rng,P,way,np.eye(4)); C=np.array([i.center for i in m.images.values()]); X=np.array([p.xyz for p in m.points.values()])
    truth=C*np.r_[st,1]
    # alone: real camera height unknown -> size guess off by the same kind of error
    s=rng.uniform(.75,1.3); Cl,Xl=C@own[:3,:3].T,X@own[:3,:3].T; k=np.cbrt(np.linalg.det(own[:3,:3]))
    M,rec=pl.room_hint(Cl,np.repeat(I3[None],len(C),0),Xl,plan,[rid],level=False,scale=s/k,h_cam=1.4)
    one.append((n,round(err(M,Cl,truth),2)))
    X=X+rng.normal(0,.06,X.shape)*NOISY; X=X if not NOISY else np.r_[X,np.c_[rng.uniform(X.min(0)-1,X.max(0)+1,(len(X)//2,3))]]
    parts.append((n,C@G[:3,:3].T+G[:3,3],X@G[:3,:3].T+G[:3,3],[rid],truth))
import time; t=time.time(); M,rec=pl.group_to_plan([p[:4] for p in parts],plan)
print(json.dumps(dict(seed=seed,rooms=len(R),doors=bool(withdoors),alone=[e for _,e in one],group=[round(err(M,p[1],p[4]),2) for p in parts],k=round(rec['scale']*np.cbrt(np.linalg.det(G[:3,:3])),3),amb=rec['ambiguous'],score=rec['score'],o=[o['score'] for o in rec.get('other_yaws') or rec['candidates']],fit=rec['fit'],sec=round(time.time()-t,1))),flush=True)
