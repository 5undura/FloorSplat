"""Where a video falls apart into several models: matches between every two of them, and how many have a 3D point in both.

  python breaks.py <section folder> [...]      (sections/<name> after register: frames/ and colmap/)
"""
import sys,sqlite3,numpy as np
from pathlib import Path
from floorsplat.colmap import model as cm
MX=2147483647
def load(sec):
    fr=sorted(f.name for f in (sec/'frames').glob('*.jpg')); ix={n:i for i,n in enumerate(fr)}
    ms=[]
    for d in sorted((sec/'colmap/sparse').iterdir()):
        try: m=cm.read_model(d)
        except Exception: continue
        if len(m.images)>=10: ms.append((d.name,m))
    ms.sort(key=lambda t:-len(t[1].images)); return fr,ix,ms
def cross(sec):
    fr,ix,ms=load(sec)
    c=sqlite3.connect(f'file:{sec}/colmap/db.db?mode=ro',uri=True); nm=dict(c.execute('select image_id,name from images'))
    P=[(ix[nm[(p-p%MX)//MX]],ix[nm[p%MX]],r,cf,np.frombuffer(b,np.uint32).reshape(-1,2) if b else None) for p,r,b,cf in c.execute('select pair_id,rows,data,config from two_view_geometries where rows>0')]
    print('==',sec.name,len(fr),[len(m.images) for _,m in ms])
    for i,(da,A) in enumerate(ms):
        for db,B in ms[i+1:]:
            ia={ix[v.name]:v for v in A.images.values()}; ib={ix[v.name]:v for v in B.images.values()}
            sh=set(ia)&set(ib); n=[];t3=0;prs=0;best=0; pp=set()
            for x,y,r,cf,M in P:
                for a,b,col in ((x,y,(0,1)),(y,x,(1,0))):
                    if a in ia and b in ib and a not in sh and b not in sh:
                        n.append((r,abs(a-b),cf)); 
                        qa=ia[a].pid[M[:,col[0]]]; qb=ib[b].pid[M[:,col[1]]]; ok=(qa>=0)&(qb>=0)&(qa<2**63-1)&(qb<2**63-1)
                        pp|=set(zip(qa[ok].tolist(),qb[ok].tolist())); prs+=ok.sum()>=15
            near=[r for r,d,_ in n if d<=8]
            if n or sh: print(f'  {len(ia)}+{len(ib)} shared images {len(sh)}, cross pairs {len(n)} (>=15: {sum(r>=15 for r,_,_ in n)}, near {len(near)}, near best {max(near,default=0)}, best {max(r for r,_,_ in n) if n else 0}), 3D-3D matches {len(pp)}, pairs with 15+ {prs}')
    un=set(range(len(fr)))-set().union(*[{ix[v.name] for v in m.images.values()} for _,m in ms]); print('  in no model',len(un))
if __name__=='__main__':
    for s in sys.argv[1:]: cross(Path(s))
