"""Join of every pair in sh/res against the reference. args: [least votes]"""
import os; os.chdir(os.environ['FJ']); import pickle,glob,sys,json; import numpy as np; from pathlib import Path; from truth import group
from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import rigid_align as ra
T=pickle.load(open('truth.pkl','rb')); size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3])))
def truth(r):
    """error of the join against the reference: median over B's images that are right in their own section. None = no common reference"""
    a,b,S=r['a'],r['b'],r['S']
    if group(a)!=group(b): return None if a[0]=='v' else dict(m=999.,rot=999.)        # videos of one mall have no common reference; two buildings never fit
    MA=T[a][0]; M,C,R,p,Rg,e,rot=T[b]; X=MA@S; k=e<1 if (e<1).any() else e<9e9; q=C@X[:3,:3].T+X[:3,3]
    return dict(m=float(np.median(np.linalg.norm(q-p,axis=1)[k])),rot=float(np.degrees(Ro.from_matrix((M[:3,:3]/size(M)).T@X[:3,:3]/size(X)).magnitude())),size=size(X)/size(M))
def near(a,b,ang=60):
    if group(a)!=group(b): return None
    d=np.linalg.norm(T[a][3][:,None]-T[b][3][None],axis=2); d[(T[a][4][:,:,2]@T[b][4][:,:,2].T)<np.cos(np.radians(ang))]=99; return float(d.min())
if __name__=='__main__':
    for f in sorted(glob.glob('sh/res/*.pkl')):
        r=pickle.load(open(f,'rb')); g=r['rec']
        if r['S'] is None or g.get('votes',0)<(int(sys.argv[1]) if len(sys.argv)>1 else 20): continue
        t=truth(r); n=near(r['a'],r['b'])
        print(r['a'],r['b'],r['t'],'JOIN' if not r['why'] else '-',{k:g[k] for k in('votes','rival','share','images_a','images_b','spread_m')},'truth',t and {k:round(v,2) for k,v in t.items()},'near',n and round(n,1),flush=True)
