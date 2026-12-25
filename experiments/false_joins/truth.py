"""Reference pose of every section (model -> world of its floor / video). T[n] = (4x4, camera centres in the model, Rwc,
reference centres, reference Rwc, metres off per image, turn off). Env FJ (see shared.py), FLAT_WORK = work folder of ../rigid_align (und/sparse)."""
import os,sys,json,pickle; os.chdir(os.environ['FJ']); from pathlib import Path; import numpy as np
from scipy.spatial.transform import Rotation as Ro
E=Path(__file__).resolve().parents[1]
group=lambda n:n[:3] if n[0]=='v' else n[:2]        # one building or one video = one reference
def slug():
    sys.path.insert(0,str(E/'slugtrails')); T={}
    import importlib
    for k,F in (x.replace('_walk','').split('=') for x in os.environ.get('FLOORS','BE=BE_2_walk E2=E2_2_walk').split()):
        sys.argv=['score',F,f'{F}_walk/p','x']; sys.modules.pop('score',None); s=importlib.import_module('score')
        for d in sorted((s.P/'sections').iterdir()):
            n=d.name
            if not (s.mdir(n)/'images.bin').exists(): print('not registered',k,n); continue
            I=sorted(s.cm.read_model(s.mdir(n)).images.values(),key=lambda i:i.name); C,R=s.cams(I); p,Rg=s.gt(n,[i.name for i in I]); M,e,rot=s.fit(C,R,p,Rg); T[f'{k}.{n}']=(M,C,R,p,Rg,e,rot)
    return T
def advio():
    sys.path.insert(0,str(E/'corridor')); import gt; T={}; names=[d.name for d in sorted(gt.P.iterdir())]; X,_,_=gt.handeye(names)
    for n in names:
        s,G,t,e,rot,C,p=gt.fit(n,X); M=np.eye(4); M[:3,:3]=s*G; M[:3,3]=t; _,_,Rc,_,Rg=gt.cams(n); T[n]=(M,C,Rc,p,G@Rc,e,rot)
    return T
def flat():
    from floorsplat.colmap import model as cm, rigid_align as ra
    G={i.name:i for i in cm.read_model(Path(os.environ['FLAT_WORK'])/'und/sparse').images.values()}; T={}
    for d in sorted(Path('apt').iterdir()):
        I=sorted(cm.read_model(d/'sparse').images.values(),key=lambda i:i.name); C=np.array([i.center for i in I]); R=np.array([i.R.T for i in I]); p=np.array([G[i.name].center for i in I]); Rg=np.array([G[i.name].R.T for i in I])
        s,Q,t=ra.umeyama(C,p); M=np.eye(4); M[:3,:3]=s*Q; M[:3,3]=t; e=np.linalg.norm(C@M[:3,:3].T+t-p,axis=1); T[f'ap.{d.name}']=(M,C,R,p,Rg,e,np.degrees(Ro.from_matrix(Rg@(Q@R).transpose(0,2,1)).magnitude()))
    return T
if __name__=='__main__':
    T={**slug(),**({} if 'FLOORS' in os.environ else {**advio(),**flat()})}; pickle.dump(T,open('truth.pkl','wb'))
    for n,x in T.items(): print(n,len(x[1]),'err med/max',round(float(np.median(x[5])),2),round(float(x[5].max()),1),'off>1m',int((x[5]>1).sum()))
    def near(a,b,mx,ang):
        d=np.linalg.norm(T[a][3][:,None]-T[b][3][None],axis=2); f=lambda R:R[:,:,2]; c=f(T[a][4])@f(T[b][4]).T; d[c<np.cos(np.radians(ang))]=99; return float(d.min())
    import itertools
    for a,b in itertools.combinations(T,2):
        if group(a)==group(b):
            print(a,b,'near(60deg)',round(near(a,b,0,60),1),'near any',round(near(a,b,0,180),1))
