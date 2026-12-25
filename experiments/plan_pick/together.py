"""Choose the alternatives of all sections of a floor together: plan scores minus COST per contradicted pair."""
import sys,itertools,pickle; import numpy as np; import at_alternatives as p; from at_alternatives import K,T,size
rad,ang,LEAST,SHARE,WIN,COST=2.,30.,20,.5,float(sys.argv[1]),1.
def run(names,alts,show=True):
    A={n:[c for c in alts[n] if c['score']>=alts[n][0]['score']-WIN] for n in names}; V={}
    for a,b in itertools.combinations(names,2):
        V[a,b]=np.zeros((len(A[a]),len(A[b])))
        for i,x in enumerate(A[a]):
            for j,y in enumerate(A[b]):
                e=g=0
                for a1,Xa in x.get('of',{a:x['X']}).items():
                    for b1,Xb in y.get('of',{b:y['X']}).items(): q=p.ev(a1,Xa,b1,Xb,rad,ang); e+=q[0]; g+=q[1]
                V[a,b][i,j]=e>=LEAST and g<SHARE*e
    best=[]
    for idx in itertools.product(*(range(len(A[n])) for n in names)):
        s=sum(A[n][i]['score'] for n,i in zip(names,idx)); s-=COST*sum(V[a,b][idx[names.index(a)],idx[names.index(b)]] for a,b in V); best.append((s,idx))
    best.sort(key=lambda c:-c[0]); 
    c0=sum(V[a,b][0,0] for a,b in V); top=best[0]; print(names,'combinations',len(best),'contradictions in the present choice',int(c0),{k:1 for k in V if V[k][0,0]})
    for k,n in enumerate(names):
        was,now=A[n][0],A[n][top[1][k]]; still=sorted({b[1][k] for b in best if b[0]>=top[0]-.05}-{top[1][k]})
        f=lambda c:f"{c['err']:.1f} m {c['rot']:.0f} deg"
        print('  ',n,'before',f(was),'->',f(now),'' if was is now else 'CHANGED','| still open:',[f(A[n][i]) for i in still][:6])
if __name__=='__main__':
    L={n:K[n]['L'] for n in K}
    for f in ('BE','E2'):
        N=[n for n in K if n[:2]==f]
        try: run(N,L)
        except MemoryError: print('too many')
