from compare import *; from floorsplat import config; from floorsplat.stages.link import warnings_for
lc=config.parse({'sections':[{'name':'a'}]}).link; rows=[]
for n,t in T.items():
    a,b=load('res',n),load('res2',n)
    if not b: continue
    w=warnings_for(b['rep'],lc)[0]
    for k in b['S']:
        if k==b['ref'] : 
            q=sig(b,k); 
            if q['of']>.02 or (a and sig(a,k)['of']>.02): print('ref bent',n,k,a and sig(a,k)['of'],q['of'])
            continue
        q=sig(b,k); o=sig(a,k) if a else None; ww=[x for x in w if x.startswith(k+':')]
        fired='bend it to fit' in ' '.join(ww); rows.append((n,k,t['kind'],t['split'],q,o,fired,len(ww)))
        print(f"{n:12}{k} {t['kind']:11}{t['split']:8} weak={int(q['weak'])} untied={int(bool(b['rep']['sections'][k].get('untied')))} bendwarn={int(fired)} warn={len(ww)} of={q['of']} bend={q['bend']} size x{q['scale']} (old x{o and o['scale']}, bend {o and o['of']}) err start {q['start'][0]} old {o and o['final'][0]} new {q['final'][0]}")
