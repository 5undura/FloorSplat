"""How far off the reference are the best positions corridor.py refused? Run in the folder of ../corridor after corridor.py. arg: repository."""
import sys; R=sys.argv[1]; sys.path[:0]=[R+"/src",R+"/experiments/corridor"]
import pickle; from gt import *
names=[d.name for d in sorted(P.iterdir()) if (mdir(d.name)[0]/'images.bin').exists() and d.name not in('v16b','v18a')]
X,n,r=handeye(names)
for a,b in [('v13a','v13f'),('v17b','v17c'),('v17a','v17b')]:
    d,CB,m,S,rec=pickle.load(open(f'w/d/{a}_{b}_first1.pkl','rb'))
    sa,Ga,ta,ea,_,Ca,pa=fit(a,X); sb,Gb,tb,eb,_,Cb,pb=fit(b,X)
    print(a,b,len(CB),len(Cb),np.abs(np.asarray(CB)-Cb).max() if len(CB)==len(Cb) else None)
    if len(CB)==len(Cb):
        q=np.asarray(CB)@S[:3,:3].T+S[:3,3]; q=sa*q@Ga.T+ta; e=np.linalg.norm(q-pb,axis=1); print('  err min/med/max',e.min().round(2),np.median(e).round(2),e.max().round(2))
