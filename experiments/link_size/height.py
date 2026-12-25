"""Relative size of two joined sections: from the join, and from the camera height each one has above its own floor. Both against the reference.
args: folder of ../false_joins"""
import os,sys,glob,pickle,json; sys.path.insert(0,sys.argv[1]); from ev import truth
import numpy as np
size=lambda M:float(np.cbrt(np.linalg.det(np.array(M)[:3,:3]))); X={}
for f in sorted(glob.glob('sh/res/*.pkl')):
    r=pickle.load(open(f,'rb')); g=r['rec']
    if r['S'] is None or r['why']: continue
    t=truth(r)
    if t is None or t['m']>3 or t['rot']>15: continue
    A,B=[json.load(open(f"sh/{r[k]}/frame.json")) for k in 'ab']; ok=all(q['rec']['scale_from']=='camera height' and 'size_unsure' not in q['rec'] for q in(A,B))
    j=np.log(size(r['S'])); h=np.log(size(B['M'])/size(A['M'])); e=np.log(t['size']); eh=h-(j-e)
    X.setdefault(r['a'][:2] if r['a'][0]!='v' else 'v',[]).append((e,eh,ok)); print(r['a'],r['b'],r['t'],'size error join %+.3f camera height %+.3f'%(e,eh),'' if ok else 'height unsure')
for k,v in X.items():
    v=np.array([x[:2] for x in v if x[2]]); 
    if len(v): print(k,len(v),'median |error| join %.3f height %.3f; max %.3f %.3f; correlation %.2f'%(*np.median(abs(v),0),*abs(v).max(0),np.corrcoef(v.T)[0,1] if len(v)>2 else np.nan))
