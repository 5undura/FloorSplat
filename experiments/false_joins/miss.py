"""Under a join, which image pairs should see the same thing and do they match? Same question inside each section = the normal rate."""
import pickle,glob,sys,json,sqlite3; import numpy as np; from ev import truth,near,size
from floorsplat.colmap import model as cm, rigid_align as ra
_m={}
def tri(n,t):
    if (n,t) not in _m: _m[n,t]=cm.read_model(f'sh/{n}/tri_{t}')
    return _m[n,t]
_t={}
def tvg(n,t):
    if n not in _t:
        c=sqlite3.connect('sh/all.db'); c.execute('PRAGMA query_only=1'); I=sorted(tri(n,'d').images)+sorted(tri(n,'f').images); lo,hi=min(I),max(I)
        _t[n]={(p//ra.MAX_ID,p%ra.MAX_ID):r for p,r in c.execute('SELECT pair_id,rows FROM two_view_geometries WHERE pair_id BETWEEN ? AND ?',(lo*ra.MAX_ID+lo,hi*ra.MAX_ID+hi)) if lo<=p%ra.MAX_ID<=hi}
    return _t[n]
def cams(m): I=sorted(m.images); return I,np.array([m.images[i].center for i in I]),np.array([m.images[i].R.T for i in I])
def overlap(Ca,Ra,Cb,Rb,sA,r=1.5,ang=25):
    d=np.linalg.norm(Ca[:,None]-Cb[None],axis=2)*sA; c=Ra[:,:,2]@Rb[:,:,2].T
    return (d<r)&(c>np.cos(np.radians(ang)))
def stats(r,rad=1.5,ang=25):
    A,B=tri(r['a'],r['t']),tri(r['b'],r['t']); S=r['S']; Ia,Ca,Ra=cams(A); Ib,Cb,Rb=cams(B); s=size(S)
    O=overlap(Ca,Ra,Cb@S[:3,:3].T+S[:3,3],S[:3,:3]/s@Rb,r['sA'],rad,ang); N=np.zeros_like(O)
    ia={i:k for k,i in enumerate(Ia)}; ib={i:k for k,i in enumerate(Ib)}
    for i,j,n in r['tvg']: N[ia[i],ib[j]]=True
    out=dict(exp=int(O.sum()),got=int((O&N).sum()),out=int((N&~O).sum()))
    # images of B standing where A stood too: share of them with at least one match to a near A image
    h=O.any(0); out['b_img']=int(h.sum()); out['b_ok']=int((O&N).any(0).sum()); h=O.any(1); out['a_img']=int(h.sum()); out['a_ok']=int((O&N).any(1).sum())
    own=[]
    for n,I,C,R,sc in ((r['a'],Ia,Ca,Ra,r['sA']),(r['b'],Ib,Cb,Rb,r['sA']*s)):
        t=tvg(n,r['t']); o=overlap(C,R,C,R,sc,rad,ang); e=g=0
        for i in range(len(I)):
            for j in range(i+1,min(len(I),i+9)):
                if o[i,j]: e+=1; g+=t.get((I[i],I[j]),0)>=15
        own.append(round(g/e,2) if e else None)
    out['own']=own; return out
if __name__=='__main__':
    lo=int(sys.argv[1]) if len(sys.argv)>1 else 25
    for f in sorted(glob.glob('sh/res/*.pkl')):
        r=pickle.load(open(f,'rb')); g=r['rec']
        if r['S'] is None or g.get('votes',0)<lo: continue
        t=truth(r); x=stats(r); fb=json.load(open(f"sh/{r['b']}/frame.json")); print(r['a'],r['b'],r['t'],'JOIN' if not r['why'] else '-',g['votes'],g['share'],'err',t and round(t['m'],1),x,'size vs guess',round(size(r['S'])*r['sA']/size(np.array(fb['M'])),2),flush=True)
