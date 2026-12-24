"""Reference poses for sections of ADVIO. Run everything from one work folder: z/<13..19>/advio-<n>/ (unpacked), w/ (made here)."""
import numpy as np,sys,os; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from floorsplat.colmap import model as cm; from scipy.spatial.transform import Rotation as Ro, Slerp
P=Path('w/p/sections'); g={}; fr={}
def yawfit(A,B):
    """similarity about the vertical (y) axis: B ~ s Ry A + t"""
    a,b=A-A.mean(0),B-B.mean(0); za,zb=a[:,2]+1j*a[:,0],b[:,2]+1j*b[:,0]; k=(np.conj(za)@zb)/(np.conj(za)@za).real; th=np.angle(k); R=Ro.from_euler('y',th).as_matrix()
    q=a@R.T; s=(q*b).sum()/(a*a).sum(); return s,R,B.mean(0)-s*R@A.mean(0)
def gt(v,t):
    """ADVIO's own orientation is tilted by up to 10 deg against ARKit and SfM, so: ARKit poses of this stretch, moved (yaw, size, shift) onto ADVIO's positions"""
    if v not in g:
        L=[np.loadtxt(f'z/{v}/advio-{v}/{f}',delimiter=',') for f in ('ground-truth/pose.csv','iphone/arkit.csv')]; g[v]=(L[0],L[1],Slerp(L[1][:,0],Ro.from_quat(L[1][:,[5,6,7,4]])))
    a,b,sl=g[v]; f=lambda A,t:np.array([np.interp(t,A[:,0],A[:,k]) for k in (1,2,3)]).T
    T=np.linspace(t.min(),t.max(),200); s,R,o=yawfit(f(b,T),f(a,T)); return s*f(b,t)@R.T+o,R@sl(np.clip(t,b[0,0],b[-1,0])).as_matrix()
def mdir(n):
    d=P/n/'data_clean'; d=d if (d/'sparse/0').exists() else P/n/'data'; return d/'sparse/0',d/'images'
def cams(n,m=None):
    m=m or cm.read_model(mdir(n)[0]); v,i,j=map(int,open(f'w/clips/{n}.mp4.txt').read().split())
    if v not in fr: fr[v]=np.loadtxt(f'z/{v}/advio-{v}/iphone/frames.csv',delimiter=',')[:,0]
    I=sorted(m.images.values(),key=lambda x:x.name); no=np.array([int(Path(x.name).stem.split('_')[-1]) for x in I])
    p,R=gt(v,fr[v][i+no]); return I,np.array([x.center for x in I]),np.array([x.R.T for x in I]),p,R
def avg(M): return Ro.from_matrix(M).mean().as_matrix()
def handeye(names):
    A,B=[],[]
    for n in names:
        _,C,Rc,p,Rg=cams(n); k=5
        a=Ro.from_matrix(np.einsum('nji,njk->nik',Rc[:-k],Rc[k:])).as_rotvec(); b=Ro.from_matrix(np.einsum('nji,njk->nik',Rg[:-k],Rg[k:])).as_rotvec()
        ok=(np.linalg.norm(a,axis=1)>.05)&(abs(np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1))<.05); A.append(a[ok]);B.append(b[ok])
    A,B=np.concatenate(A),np.concatenate(B); X,r=Ro.align_vectors(A,B); return np.diag([1.,-1,-1]),len(A),r/np.sqrt(len(A))   # A = X B
def fit(n,X):
    """model -> GT world, robust to a few misplaced cameras: s,G,t, position errors, rotation errors, cameras, GT"""
    _,C,Rc,p,Rg=cams(n); Gi=Rg@X.T@np.transpose(Rc,(0,2,1)); k=np.ones(len(C),bool)
    for _ in range(15):
        G=avg(Gi[k]); rot=np.degrees(Ro.from_matrix(G@Rc@X@np.transpose(Rg,(0,2,1))).magnitude()); Q=C@G.T
        q=Q[k]-Q[k].mean(0); s=(q*(p[k]-p[k].mean(0))).sum()/(q*q).sum(); t=(p[k]-s*Q[k]).mean(0); e=np.linalg.norm(s*Q+t-p,axis=1)
        n_=(e<max(2.5*np.median(e),.1))&(rot<max(3*np.median(rot),2))
        if (n_==k).all(): break
        k=n_
    return s,G,t,e,rot,C,p
