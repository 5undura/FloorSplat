"""For every section: its alternatives (and the truth) against every other section at its TRUE place (best case for the idea)."""
import os,sys,pickle,glob; from pathlib import Path; import numpy as np; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src')); from floorsplat.colmap import model as cm
FJ=os.environ['FJ']; T=pickle.load(open(FJ+'/truth.pkl','rb')); K=pickle.load(open('cand.pkl','rb')); size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3])))
_m={}
def tri(n,t='d'):
    if n not in _m:
        m=cm.read_model(f'{FJ}/sh/{n}/tri_{t}'); I=sorted(m.images); _m[n]=(I,np.array([m.images[i].center for i in I]),np.array([m.images[i].R.T for i in I]))
    return _m[n]
def at(n,M): I,C,R=tri(n); return C@M[:3,:3].T+M[:3,3],(M[:3,:3]/size(M)@R)[:,:,2]
N={}
for f in glob.glob(FJ+'/sh/res/*~d.pkl'):
    r=pickle.load(open(f,'rb')); a,b=r['a'],r['b']
    if a not in T or b not in T: continue
    ia={i:k for k,i in enumerate(tri(a)[0])}; ib={i:k for k,i in enumerate(tri(b)[0])}; X=np.zeros((len(ia),len(ib)),int)
    for i,j,n in r['tvg']: X[ia[i],ib[j]]=n
    N[a,b]=X; N[b,a]=X.T
def ev(a,Ma,b,Mb,rad=2.,ang=30,least=15):
    (Pa,Fa),(Pb,Fb)=at(a,Ma),at(b,Mb); d=np.linalg.norm((Pa[:,None]-Pb[None])[:,:,:2],axis=2); O=(d<rad)&(Fa@Fb.T>np.cos(np.radians(ang))); X=N[a,b]>=least
    return int(O.sum()),int((O&X).sum()),int(X.sum())
if __name__=='__main__':
    rad=float(sys.argv[1]) if len(sys.argv)>1 else 2.; ang=float(sys.argv[2]) if len(sys.argv)>2 else 30
    for n in K:
        O=[m for m in K if m[:2]==n[:2] and m!=n]; print('==',n,'matched image pairs with others:',{m[3:]:ev(m,T[m][0],n,T[n][0])[2] for m in O})
        rows=[('TRUTH',T[n][0],None)]+[(f"{c['score']-K[n]['L'][0]['score']:+.2f} {c['err']:.1f}m {c['rot']:.0f}deg"+(' RIGHT' if c['err']<2 and c['rot']<10 else ''),c['X'],c) for c in K[n]['L'][:8]]
        for t,M,_ in rows:
            e=[(m[3:],*ev(m,T[m][0],n,M,rad,ang)[:2]) for m in O]; print(f'   {t:28s}',' '.join(f'{m}:{g}/{x}' for m,x,g in e if x>=5) or 'no overlap predicted')
