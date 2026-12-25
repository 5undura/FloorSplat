"""Made-up corridor floors: every section placed on the plan from its captured rooms alone. One JSON line per section.
args: first seed, number of floors, new | old | group, [hard] [missing]
missing: half of the corridors nobody chose are not in the plan.
hard: the plan is off by up to 5% per axis, a third of the wall length is missing in patches (white wall, no points), 1 to 2 m wide recesses
0.4 m deep that the plan does not have, a third of stray points.
Kinds: straight = one corridor walked along; corner = two corridors, both registered; part = two captured, only one registered."""
import sys,json,time; from pathlib import Path; ROOT=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import types; import numpy as np; import test_layout_place as T
from floorsplat import placement as pl; from floorsplat.colmap import layout_place as lp
NS=types.SimpleNamespace
def outline(B):
    """walls of corridor boxes (x0,y0,x1,y1) that run into each other: box edges without the parts that open into another box"""
    out=[]
    for i,(a,b,c,d) in enumerate(B):
        for p,q in (((a,b),(c,b)),((c,b),(c,d)),((c,d),(a,d)),((a,d),(a,b))):
            p,q=np.array(p,float),np.array(q,float); n=max(2,int(np.linalg.norm(q-p)/.05)); t=(np.arange(n)+.5)/n; X=p+t[:,None]*(q-p)
            keep=np.ones(n,bool)
            for j,(e,f,g,h) in enumerate(B):
                if j!=i: keep&=~((X[:,0]>e-.02)&(X[:,0]<g+.02)&(X[:,1]>f-.02)&(X[:,1]<h+.02))
            k=np.flatnonzero(np.diff(np.r_[0,keep.astype(int),0]))
            out+=[(p+(q-p)*u/n,p+(q-p)*v/n) for u,v in zip(k[::2],k[1::2]) if v-u>2]
    return np.array(out)
def floor(rng):
    """a long corridor with 2 to 4 side corridors, sometimes closed to a ring by a second long one"""
    L,w=rng.uniform(28,60),rng.uniform(1.8,3.4); B=[(0,0,L,w)]; D=rng.uniform(12,30); xs=[]
    for _ in range(rng.integers(2,5)):
        ww=rng.uniform(1.8,3.2); x=rng.uniform(0,L-ww)
        if all(abs(x-o)>6 for o in xs):
            xs.append(x); up=rng.random()<.7; d=D if up else rng.uniform(8,25); B.append((x,w,x+ww,w+d) if up else (x,-d,x+ww,0))
    if rng.random()<.5: B.append((0,w+D,L*rng.uniform(.6,1),w+D+rng.uniform(1.8,3)))
    return B
def touch(a,b): return a[0]<=b[2]+.01 and b[0]<=a[2]+.01 and a[1]<=b[3]+.01 and b[1]<=a[3]+.01
def axis(b): return 0 if b[2]-b[0]>b[3]-b[1] else 1
def walk(rng,b,frm=None):
    """there along the middle of a corridor; frm: start from the end nearer to this point"""
    k=axis(b); lo,hi=b[k]+rng.uniform(.8,3),b[k+2]-rng.uniform(.8,3); m=(b[1-k]+b[3-k])/2+rng.uniform(-.3,.3); P=[np.zeros(2),np.zeros(2)]
    for p,v in zip(P,(lo,hi)): p[k],p[1-k]=v,m
    if frm is not None and np.linalg.norm(P[1]-frm)<np.linalg.norm(P[0]-frm) or frm is None and rng.random()<.5: P=P[::-1]
    return P
def sections(rng,B):
    out=[('straight',[i],walk(rng,b)) for i,b in enumerate(B)]
    for i in range(len(B)):
        for j in range(i+1,len(B)):
            if axis(B[i])!=axis(B[j]) and touch(B[i],B[j]):
                k=axis(B[i]); x=np.zeros(2); x[k],x[1-k]=(B[j][k]+B[j][k+2])/2,(B[i][1-k]+B[i][3-k])/2
                a=walk(rng,B[i],x)[::-1]; b=walk(rng,B[j],x)
                out.append(('corner',[i,j],[a[0],x,b[-1]])); q=int(rng.integers(2)); out.append(('part',[i,j],walk(rng,B[[i,j][q]])))
    return [out[k] for k in sorted(rng.choice(len(out),min(4,len(out)),replace=False))]
HARD='hard' in sys.argv
def world(seed):
    rng=np.random.default_rng(seed); B=floor(rng); S=outline(B); T.segments=lambda:S; P=[]
    for a,b in S: n=int(np.linalg.norm(b-a)*2.6*12); P.append(np.c_[a+(b-a)*rng.random((n,1)),rng.uniform(0,2.6,n)])
    P=np.concatenate(P); e=.05 if HARD else .02; st=rng.uniform(1-e,1+e,2)
    rooms=[NS(id=f'c{i}',name=f'c{i}',floor=(np.array([(a,b),(c,b),(c,d),(a,d)],float)*st).tolist(),floor_z=0.,height=2.6) for i,(a,b,c,d) in enumerate(B)]
    return rng,B,P,st,NS(rooms=rooms,doors=[])
def patches(rng,X):
    """walls without points and recesses, both 1 to 4 m blobs on the plan view"""
    lo,hi=X.min(0),X.max(0); keep=np.ones(len(X),bool); X=X.copy(); n=int(len(X)*.67)
    while keep.sum()>n: c=X[rng.integers(len(X)),:2]; keep&=np.linalg.norm(X[:,:2]-c,axis=1)>rng.uniform(.5,2)
    X=X[keep]
    for _ in range(int(np.linalg.norm((hi-lo)[:2])/6)): k=np.linalg.norm(X[:,:2]-X[rng.integers(len(X)),:2],axis=1)<rng.uniform(.5,1); X[k,:2]+=rng.uniform(-.4,.4,2)
    return X
def parts(seed):
    rng,B,P,st,plan=world(seed)
    for kind,ids,way in sections(rng,B):
        m=T.film(rng,P,way,np.eye(4)); C=np.array([i.center for i in m.images.values()]); X=np.array([p.xyz for p in m.points.values()])
        if HARD: X=patches(rng,X)
        n=len(X)//(2 if HARD else 4); X=np.r_[X+rng.normal(0,.04,X.shape),np.c_[rng.uniform(X.min(0)-1,X.max(0)+1,(n,3))]]    # noise and a fifth of stray points
        s=rng.uniform(.8,1.1); G=lp._sim(rng.uniform(0,360),s,rng.uniform(-9,9,2),np.zeros(2)); f=lambda Q:Q@G[:3,:3].T+G[:3,3]
        yield kind,[f'c{i}' for i in ids],f(C),f(X),C*np.r_[st,1],G,s,plan
if __name__=='__main__':
    how=sys.argv[3]
    for seed in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
        for kind,ids,C,X,truth,G,s,plan in parts(seed):
            if 'missing' in sys.argv: r=np.random.default_rng([seed,len(C)]); plan=NS(rooms=[q for q in plan.rooms if q.id in ids or r.random()<.5],doors=[])
            t=time.process_time(); I=np.repeat(np.eye(3)[None],len(C),0)
            if how=='old': M,rec=pl.room_hint(C,I,X,plan,ids,level=False,scale=1.0,h_cam=1.4*s)
            elif how=='group': M,rec=pl.group_to_plan([('x',C,X,ids)],plan)
            else: M,rec=pl.room_hint(C,I,X,plan,ids,level=False,scale=1.0,h_cam=1.4*s,size_free=True)
            E=M[:3,:3]@G[:3,:3]; turn=round(float(np.degrees(np.arctan2(E[1,0],E[0,0]))))%360
            e=float(np.median(np.linalg.norm((C@M[:3,:3].T+M[:3,3]-truth)[:,:2],axis=1)))
            print(json.dumps(dict(seed=seed,kind=kind,err=round(e,2),turn=turn,ok=e<2 and min(turn,360-turn)<10,flag=bool(rec['ambiguous'] or rec.get('poor_fit')),size=round(1/s,2),k=round(float(np.cbrt(np.linalg.det(M[:3,:3]))),2),
                fit=rec['fit'],other=rec.get('other'),sec=round(time.process_time()-t,1),scores=[c['score'] for c in rec.get('candidates',[])] or [rec['score']]+[o['score'] for o in rec['other_yaws']])),flush=True)
