"""As sweep.py, but an image pair is expected to match when both see the same surface under the join: at least `f` of the 3D points of each image
lie within `r` metres of a point of the other. Walls between two near cameras no longer count."""
from miss import *; from ev import T; from sweep import good
from scipy.spatial import cKDTree as K
G=[(.1,.3),(.1,.5),(.2,.3),(.2,.5),(.3,.5),(.3,.7)]
def at(r,S,sA,ga=None,gb=None,ang=30):
    A,B=tri(r['a'],r['t']),tri(r['b'],r['t']); Ia,Ca,Ra=cams(A); Ib,Cb,Rb=cams(B); s=size(S); N={(i,j) for i,j,n in r['tvg'] if n>=15}
    X=lambda m,i,M:np.array([m.points[p].xyz if hasattr(m.points[p],'xyz') else m.points[p] for p in np.unique(m.images[i].pid) if p in m.points]).reshape(-1,3)@M[:3,:3].T+M[:3,3]
    PA=[X(A,i,np.eye(4))*sA for i in Ia]; PB=[X(B,i,S)*sA for i in Ib]; KA=[K(p) if len(p)>29 else None for p in PA]; KB=[K(p) if len(p)>29 else None for p in PB]
    c=Ra[:,:,2]@(S[:3,:3]/s@Rb)[:,:,2].T; out=np.zeros((len(G),2),int)
    for i in range(len(Ia)):
        for j in np.nonzero(c[i]>np.cos(np.radians(ang)))[0]:
            if KA[i] is None or KB[j] is None or (ga is not None and not(ga[i] and gb[j])): continue
            if (PA[i].max(0)<PB[j].min(0)-.3).any() or (PB[j].max(0)<PA[i].min(0)-.3).any(): continue
            da,db=KB[j].query(PA[i],distance_upper_bound=.31)[0],KA[i].query(PB[j],distance_upper_bound=.31)[0]; got=(Ia[i],Ib[j]) in N
            for k,(q,f) in enumerate(G):
                if min((da<q).mean(),(db<q).mean())>=f: out[k]+=(got,1)
    return [tuple(map(int,o)) for o in out]
if __name__=='__main__':
    print('metres,share',G)
    for f in sorted(glob.glob('sh/res/*.pkl')):
        r=pickle.load(open(f,'rb')); a,b=r['a'],r['b']; n=near(a,b)
        if n is not None and n<6 and a in T:
            print('TRUE',a,b,r['t'],at(r,np.linalg.inv(T[a][0])@T[b][0],size(T[a][0]),good(a,r['t']),good(b,r['t'])),'joined' if not r['why'] else '-',flush=True)
        if r['S'] is not None and not r['why']:
            t=truth(r); print('JOIN',a,b,r['t'],at(r,r['S'],r['sA']),t and round(t['m'],1),flush=True)
