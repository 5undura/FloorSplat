"""How many pairs were measured and every join among them, with its error against the reference."""
import glob,pickle,os,collections
from ev import truth,near,T
from truth import group
c=collections.Counter(); J=[]
for f in glob.glob('sh/res/*.pkl'):
    r=pickle.load(open(f,'rb')); a,b,t=r['a'],r['b'],r['t']; k='ap' if a[:2]=='ap' else 'SlugTrails' if a[:2] in('BE','E2') else 'ADVIO'
    same=group(a)==group(b); has=r['S'] is not None; j=has and not r['why']
    c[k,t,'same' if same else 'other building']+=1
    if j:
        e=truth(r); J.append((k,t,a,b,r['rec']['votes'],r['rec']['share'],e and round(e['m'],1)))
for x in sorted(c.items()): print(x)
for x in sorted(J): print(x)
