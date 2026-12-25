"""Right joins of the flat with section B bent on purpose (../chunk_vote/chunks.py): how many does a higher share limit lose? args: degrees..."""
import os,sys,glob,pickle; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'chunk_vote')); import numpy as np
from chunks import bend; from shared import load,judge; from floorsplat.colmap import rigid_align as ra
os.chdir(os.environ['FJ'])
for deg in map(float,sys.argv[1:]):
    s=[]
    for f in sorted(glob.glob('sh/res/ap.*.pkl')):
        r=pickle.load(open(f,'rb'))
        if r['why']: continue
        q,_,_=bend(dict(d=r['d'],CB=load(r['b'])[3]),deg,1.) if deg else (dict(d=r['d'],CB=load(r['b'])[3]),0,0)
        S,rec=ra.align(q['d'],q['CB'],r['sA'])
        if not judge(S,rec): s.append((rec['share'],r['t']))
    s.sort(); print('bend',deg,'joined',len(s),{t:sum(x[1]==t for x in s) for t in 'fd'},'below 0.6:',sum(x[0]<.6 for x in s),{t:sum(x[1]==t and x[0]<.6 for x in s) for t in 'fd'},'shares',[round(x[0],2) for x in s][:8],flush=True)
