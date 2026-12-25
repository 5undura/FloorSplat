"""Held-out floors: every pair of sections within a floor, both searches; then the 60% limit against 50% and the reference.
args: run [floor tags] | report. Env as shared.py plus FLOORS. run: prep, pairs (finished ones are kept)."""
import itertools,sys; import shared as h
LO,VOTES,FOLD=.6,30,.05
if sys.argv[1]=='run':
    (h.O/'res').mkdir(exist_ok=True)
    for k in sys.argv[2:] or h.R:
        N=[n for n in h.NAMES if n.startswith(k+'.') and h.src(n).model_dir.joinpath('images.bin').exists()]
        for n in N: h.prep(n)
        for a,b in itertools.combinations(N,2): h.pair(a,b)
    sys.exit()
import glob,pickle; from ev import truth,near,T
folded={n for n,x in T.items() if (x[5]>1).mean()>FOLD}; print('folded',{n:f'{(T[n][5]>1).mean():.0%}' for n in sorted(folded)}); rows=[]
for f in sorted(glob.glob('sh/res/*.pkl')):
    r=pickle.load(open(f,'rb')); g=r['rec']; a,b=r['a'],r['b']
    e=truth(r)['m'] if r['S'] is not None else None
    rows.append(dict(a=a,b=b,t=r['t'],votes=g.get('votes',0),share=g.get('share',0),rival=g.get('rival',0),join50=r['S'] is not None and not r['why'],off=e,near=near(a,b),fold=bool({a,b}&folded)))
kind=lambda r:'right' if r['off']<2 else 'wrong' if r['off']>5 else 'between'
for fold in (False,True):
    R=[r for r in rows if r['fold']==fold]; J=[r for r in R if r['join50']]; V=[r for r in R if r['off'] is not None and r['votes']>=VOTES]
    print('\n== one section folded' if fold else '\n== sound sections','| searches',len(R),'| pairs that stand within 5 m and look the same way',len({(r['a'],r['b']) for r in R if r['near']<5}))
    for k in ('right','between','wrong'):
        j=[r for r in J if kind(r)==k]; v=sorted(r['share'] for r in V if kind(r)==k); print(k,'joined at 50%:',len(j),'at 60%:',sum(r['share']>=LO for r in j),'| places with 30+ points:',len(v),'share',v and (v[0],v[-1]),'below 60%:',sum(x<LO for x in v))
    for r in sorted(V,key=lambda r:r['share']): print('  ',r['a'],r['b'],r['t'],'votes',r['votes'],'share',r['share'],'rival',r['rival'],'off',round(r['off'],1),kind(r),'JOIN' if r['join50'] else 'refused','near',round(r['near'],1))
