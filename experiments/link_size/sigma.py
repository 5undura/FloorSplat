"""Uncertainty of the size of a join from its own matches: refit on halves / leave-out blocks of B's images. Compared with the true size error.
args: folder of ../false_joins"""
import os,sys,glob,pickle; sys.path.insert(0,sys.argv[1]); from ev import truth
import numpy as np; from floorsplat.colmap import rigid_align as ra
size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3])))
def sub(d,k): return {q:v[k] for q,v in d.items()}
def jack(r,K=5):
    d=r['d']; w=ra.spans(d)>=ra.MIN_SPAN; d=sub(d,w); S=r['S']; s=size(S); R=S[:3,:3]/s; t=S[:3,3]
    tol=ra.MAX_ERR; inl=ra.errors(d,s,R,t)<tol; di=sub(d,inl); b=np.unique(di['b']); out=[]
    lab=dict(zip(b,(np.arange(len(b))*K//len(b)))); L=np.array([lab[x] for x in di['b']])
    for c in range(K):
        k=L!=c
        if k.sum()<12: continue
        q=ra._refine(sub(di,k),s,R,t,tol)
        out.append(np.log(float(q[0])/s))
    n=len(out); return float(np.sqrt((n-1)/n*np.sum((np.array(out)-np.mean(out))**2))) if n>2 else None,n
if __name__=='__main__':
    X=[]
    for f in sorted(glob.glob('sh/res/*.pkl')):
        r=pickle.load(open(f,'rb')); g=r['rec']
        if r['S'] is None or r['why']: continue
        t=truth(r)
        if t is None or t['m']>3 or t['rot']>15: continue
        j,n=jack(r); e=abs(np.log(t['size'])); X.append((r['a'][:2],j,e)); print(r['a'],r['b'],r['t'],'votes',g['votes'],'spread',g['spread_m'],'size err %.3f'%e,'sigma %.4f'%j if j is not None else None,n,'ratio %.1f'%(e/j) if j else '',flush=True)
