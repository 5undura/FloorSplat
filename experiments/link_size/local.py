"""Is the size error of a join the size each section has just where the two overlap? A section's own size changes a little along its path; the
join only sees the overlap. args: folder of ../false_joins, more images on each side"""
import os,sys,glob,pickle; sys.path.insert(0,sys.argv[1]); from ev import truth; from truth import *
import numpy as np; from ref import sim; from shared import load; from floorsplat.colmap import rigid_align as ra, model as cm
size=lambda M:float(np.cbrt(np.linalg.det(np.array(M)[:3,:3]))); X=[]; more=int(sys.argv[2]) if len(sys.argv)>2 else 0
Tt=pickle.load(open('truth.pkl','rb'))
def loc(n,ids,tag):
    m=cm.read_model(f'sh/{n}/tri_{tag}'); P=np.array([m.images[i].center for i in ids if i in m.images]); C,p=Tt[n][1],Tt[n][3]
    k=np.unique([np.linalg.norm(C-q,axis=1).argmin() for q in P]); k=np.unique(np.clip((k[:,None]+np.arange(-more,more+1)).ravel(),0,len(C)-1))
    return np.log(sim(C[k],p[k])[0]/size(Tt[n][0])),float(np.linalg.norm(np.ptp(p[k],0)))
for f in sorted(glob.glob('sh/res/*.pkl')):
    r=pickle.load(open(f,'rb')); g=r['rec']
    if r['S'] is None or r['why']: continue
    t=truth(r)
    if t is None or t['m']>3 or t['rot']>15: continue
    d=r['d']; S=r['S']; s=size(S); i=ra.errors(d,s,S[:3,:3]/s,S[:3,3])<ra.MAX_ERR; a,ea=loc(r['a'],np.unique(d['a'][i]),r['t']); b,eb=loc(r['b'],np.unique(d['b'][i]),r['t'])
    e=np.log(t['size']); X.append((r['a'][:2],e,b-a)); print(r['a'],r['b'],r['t'],'size error %+.3f local size A %+.3f (%.1f m) B %+.3f (%.1f m) -> expected %+.3f'%(e,a,ea,b,eb,b-a))
for k in ('ap','E2','v1'):
    v=np.array([x[1:] for x in X if x[0]==k]); print(k,len(v),'median |error| %.3f, unexplained %.3f; correlation %.2f'%(np.median(abs(v[:,0])),np.median(abs(v[:,0]-v[:,1])),np.corrcoef(v.T)[0,1] if len(v)>2 else np.nan))
