"""Share of expected image pairs that match, at the join (wrong ones) and at the true place (right ones), for several radii and angles."""
from miss import *; from ev import T; 
def at(r,S,sA,rad,ang,ga=None,gb=None,least=15):
    A,B=tri(r['a'],r['t']),tri(r['b'],r['t']); Ia,Ca,Ra=cams(A); Ib,Cb,Rb=cams(B); s=size(S)
    O=overlap(Ca,Ra,Cb@S[:3,:3].T+S[:3,3],S[:3,:3]/s@Rb,sA,rad,ang); N=np.zeros_like(O); ia={i:k for k,i in enumerate(Ia)}; ib={i:k for k,i in enumerate(Ib)}
    for i,j,n in r['tvg']: N[ia[i],ib[j]]=n>=least
    if ga is not None: O&=ga[:,None]&gb[None]
    return int((O&N).sum()),int(O.sum())
def good(n,t):
    """images of the set that sit right in their own section"""
    m=tri(n,t); P=[m.images[i].center for i in sorted(m.images)]; C=T[n][1]; e=T[n][5]; return np.array([e[np.linalg.norm(C-p,axis=1).argmin()]<1 for p in P])
G=[(1,20),(1.5,25),(2,30),(3,30),(2,45),(3,45)]
if __name__=='__main__':
    print('rad,ang',G)
    for f in sorted(glob.glob('sh/res/*.pkl')):
        r=pickle.load(open(f,'rb')); a,b=r['a'],r['b']; 
        if near(a,b) is not None and near(a,b)<6 and a in T:
            S=np.linalg.inv(T[a][0])@T[b][0]; print('TRUE',a,b,r['t'],[at(r,S,size(T[a][0]),x,y,good(a,r['t']),good(b,r['t'])) for x,y in G],'joined' if not r['why'] else '-')
        if r['S'] is not None and not r['why']:
            t=truth(r); print('JOIN',a,b,r['t'],[at(r,r['S'],r['sA'],x,y) for x,y in G],t and round(t['m'],1))
