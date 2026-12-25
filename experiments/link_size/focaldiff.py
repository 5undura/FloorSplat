"""Difference of the focal lengths two sections found, against the size error of their join (right joins). args: folder of ../false_joins"""
import os,sys,glob,pickle; sys.path.insert(0,sys.argv[1]); from ev import truth
import numpy as np; from pathlib import Path; from floorsplat.colmap import model as cm; from scipy.stats import spearmanr
F={}
def f(n):
    if n not in F: F[n]=float(np.sqrt(np.prod(next(iter(cm.read_cameras(Path(f'sh/{n}/tri_d')).values())).params[:2])))
    return F[n]
R={}
for p in sorted(glob.glob('sh/res/*~d.pkl')+glob.glob('sh/res/*~f.pkl')):
    r=pickle.load(open(p,'rb'))
    if r['S'] is None or r['why']: continue
    t=truth(r)
    if t is None or t['m']>3: continue
    R[Path(p).stem]=(np.log(f(r['b'])/f(r['a'])),np.log(t['size']),r['rec']['share'],r['rec']['err'])
for k,v in R.items(): print(k,'focal B/A %+.3f size error %+.3f share %.2f err %.4f'%v)
for n,s in(('flat','ap'),('other',('E2','BE','v'))):
    Q=np.array([v for k,v in R.items() if k.startswith(s)]); print(n,len(Q),'signed correlation %.2f'%np.corrcoef(Q[:,0],Q[:,1])[0,1],'abs rank %.2f'%spearmanr(abs(Q[:,0]),abs(Q[:,1]))[0],'max focal difference %.3f'%abs(Q[:,0]).max())
