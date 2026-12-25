"""Tables of place_focal.py's votes: right and wrong places apart, joins under today's limits (60% of the matches must agree). args: folder of ../false_joins; env FJ, OUT"""
import os,sys; sys.path.insert(0,sys.argv[1]); from ev import truth
import pickle; from pathlib import Path; import numpy as np
L=pickle.load(open(Path(os.environ['OUT'])/'votes.pkl','rb')); RIGHT_M=float(os.environ.get('RIGHT_M',3))
K={}
for (k,v),r in L.items(): K.setdefault(k,{})['com' if v in('same','both') else v]=r
def grade(r):
    if r['S'] is None: return 'none'
    t=truth(r); return 'unknown' if t is None else 'right' if t['m']<RIGHT_M else 'wrong'
def join(r): return r['S'] is not None and not r['why'] and r['rec']['share']>=.6
print('searches',len(K),'both sections in the group',sum(x['was']['both'] for x in K.values()))
C={}
for k,x in sorted(K.items()):
    g={v:grade(r) for v,r in x.items()}; j={v:join(r) for v,r in x.items()}; n={v:r['rec'].get('votes',0) for v,r in x.items()}
    for v in x: C.setdefault((v,g[v],'join' if j[v] else 'votes>=30' if n[v]>=30 else 'less'),[]).append(k)
    if max(n.values())>=20 or any(j.values()):
        print(k.ljust(14),*['| %s %-7s %s %4d %.3f %-14s'%(v,g[v],'JOIN' if j[v] else '-   ',n[v],x[v]['rec'].get('share',0),'%.2f m %+.1f%%'%(t['m'],100*np.log(t['size'])) if x[v]['S'] is not None and (t:=truth(x[v])) and 'size' in t else '') for v in('was','own','com')])
for c in sorted(C): print(c,len(C[c]),C[c] if c[2]!='less' else '')
for q in('right','wrong'):
    P=[x for x in K.values() if grade(x['was'])==q==grade(x['com']) and max(x[v]['rec'].get('votes',0) for v in('was','com'))>=(30 if q=='right' else 10)]
    if not P: continue
    A={v:np.array([[x[v]['rec']['votes'],x[v]['rec']['share'],abs(np.log(truth(x[v]).get('size',np.nan)))] for x in P]) for v in('was','own','com') if all(x[v]['S'] is not None for x in P)}
    for v,a in A.items(): print(q,len(P),v,'votes median %.0f'%np.median(a[:,0]),'share median %.3f least %.3f most %.3f'%(np.median(a[:,1]),a[:,1].min(),a[:,1].max()),'size off median %.1f%%'%(100*np.nanmedian(a[:,2])),'votes against was x%.2f'%np.median(a[:,0]/A['was'][:,0]),'share %+.3f'%np.median(a[:,1]-A['was'][:,1]))
