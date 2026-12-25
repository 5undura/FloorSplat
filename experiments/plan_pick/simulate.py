"""Made-up floors of ../plan_turn: does 'images that would see the same place must match' choose better than the plan alone?
Two images match when they really stand within 2 m and look within 30 degrees; nothing else matches.
args: first seed, number of floors. One JSON line per section: 0 = plan alone, 1 = with the images."""
import sys,json,itertools; import importlib.util; from pathlib import Path; import numpy as np
lo,n=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x','hard']; q=importlib.util.spec_from_file_location('floors',Path(__file__).resolve().parents[1]/'plan_turn/simulate.py'); S=importlib.util.module_from_spec(q); q.loader.exec_module(S)
from floorsplat import placement as pl
box={}; org=pl.plan_search
def spy(*a,**k): box['f']=org(*a,**k); return box['f']
pl.plan_search=spy; size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3])))
def way(P):
    k=max(1,len(P)//60); d=np.empty_like(P)
    for i in range(len(P)): d[i]=P[min(i+k,len(P)-1)]-P[max(i-k,0)]
    return d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
def O(P,Q,r=2.,a=30): return (np.linalg.norm(P[:,None]-Q[None],axis=2)<r)&(way(P)@way(Q).T>np.cos(np.radians(a)))
for seed in range(lo,lo+n):
    sec=[]
    for kind,ids,C,X,truth,G,s,plan in S.parts(seed):
        I=np.repeat(np.eye(3)[None],len(C),0); M,rec=pl.room_hint(C,I,X,plan,ids,level=False,scale=1.0,h_cam=1.4*s,size_free=True)
        L=[]; f=box['f']
        for c in f[:12]:
            if c['score']<f[0]['score']-.1: break
            q=C[:,:2]@c['A'].T+c['t']; E=c['A']@G[:2,:2]; t=abs(np.degrees(np.arctan2(E[1,0],E[0,0]))); e=float(np.median(np.linalg.norm(q-truth[:,:2],axis=1))); i=np.linspace(0,len(q)-1,min(150,len(q))).astype(int); L.append((c['score'],e<2 and t<10,q[i],e))
        sec.append((kind,L,truth[np.linspace(0,len(C)-1,min(150,len(C))).astype(int),:2],bool(rec.get('poor_fit'))))
    m=len(sec); real={(a,b):O(sec[a][2],sec[b][2]) for a,b in itertools.combinations(range(m),2)}; V={}
    for (a,b),R in real.items():
        V[a,b]=np.zeros((len(sec[a][1]),len(sec[b][1])),bool)
        for i,x in enumerate(sec[a][1]):
            for j,y in enumerate(sec[b][1]): o=O(x[2],y[2]); V[a,b][i,j]=o.sum()>=20 and (o&R).sum()<.5*o.sum()
    al=[]
    for idx in itertools.product(*(range(min(len(x[1]),10)) for x in sec)): al.append((sum(x[1][i][0] for x,i in zip(sec,idx))-sum(V[a,b][idx[a],idx[b]] for a,b in V),idx))
    top=max(al,key=lambda c:(c[0],[-i for i in c[1]]))
    for k,x in enumerate(sec):
        joins=any(R.sum()>=20 for (a,b),R in real.items() if k in (a,b)); L=x[1]; w=L[0]; z=L[top[1][k]]; open2=len({i[1][k] for i in al if i[0]>=top[0]-.05})>1
        print(json.dumps(dict(seed=seed,kind=x[0],joins=joins,ok0=bool(w[1]),err0=round(w[3],1),warn0=len([1 for c in L if c[0]>=w[0]-.05])>1 or x[3],ok1=bool(z[1]),err1=round(z[3],1),warn1=open2 or x[3],there=any(c[1] for c in L),conf=bool(any(V[a,b][0,0] for a,b in V if k in (a,b))))),flush=True)
