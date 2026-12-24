"""Do chunks of section B, each voting alone on the matches already made, agree on where B goes?
chunks.py table <dump.pkl...>   per pair: confident chunks / disagreeing pairs of them / largest agreeing group, for 3 and 4 chunks
chunks.py detail <dump.pkl...>  every chunk of 4: votes, rival, images, share, distance to the whole placement and to the reference
chunks.py bend <dump.pkl...>    the same pairs with B bent on purpose (needs right pairs with a reference)
A dump is a pickled dict: d, CB, m (arguments of rigid_align.align), S, rec (its answer), kind, truth (4x4 B -> A or None)."""
import sys,pickle,os,itertools; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import rigid_align as ra, seam_register as sr
def cen(d,idx): return -np.einsum('nji,nj->ni',d['Rb'][idx],d['tb'][idx])
def split(d,K,mode):
    b=d['b']; u,first=np.unique(b,return_index=True)
    if mode=='range': e=np.linspace(u[0],u[-1]+1,K+1); lab=np.searchsorted(e,b,'right')-1
    else: r=np.argsort(np.argsort(b,kind='stable')); q=r*K//len(b); m={x:q[b==x].min() for x in u}; lab=np.array([m[x] for x in b])
    return lab,u,first
def dist(P,S,T,m):
    f=lambda M:P@M[:3,:3].T+M[:3,3]; A,B=S[:3,:3],T[:3,:3]; sa,sb=np.cbrt(np.linalg.det(A)),np.cbrt(np.linalg.det(B))
    return float(np.median(np.linalg.norm(f(S)-f(T),axis=1)))*m,float(np.degrees(np.arccos(np.clip((np.trace(A.T@B)/sa/sb-1)/2,-1,1)))),sb/sa
def run(p,K,mode):
    o=pickle.load(open(p,'rb')) if isinstance(p,str) else p; d=o['d']
    if not d: return o,[]
    w=ra.spans(d)>=ra.MIN_SPAN; d={k:v[w] for k,v in d.items()}
    if not w.any(): return o,[]
    lab,u,first=split(d,K,mode); C=cen(d,first); L=np.array([lab[i] for i in first]); out=[]
    for c in range(K):
        k=lab==c
        if k.sum()<6: out.append(None); continue
        S,rec=ra.align({a:v[k] for a,v in d.items()},C[L==c],o['m']); out.append(None if S is None else dict(S=S,C=C[L==c],rec=rec,d={a:v[k] for a,v in d.items()}))
    return o,out
def ok(c,votes=10,images=3): 
    r=c['rec']; return r['votes']>=votes and r['images_b']>=images and r['rival']<.5*r['votes']
def agree(x,y,m):
    C=np.concatenate([x['C'],y['C']]); a=dist(C,x['S'],y['S'],m); return a[0]<=ra.RIVAL_M and a[1]<=ra.RIVAL_DEG and 1/1.25<a[2]<1.25,a
def rules(o,cs,lo=10,im=3):
    g=[c for c in cs if c and ok(c,lo,im)]; prs=[agree(x,y,o['m'])[0] for x,y in itertools.combinations(g,2)]
    best=0
    for c in g: best=max(best,sum(agree(c,x,o['m'])[0] for x in g))
    return len(g),prs.count(False),best
def bend(o,deg,frac):
    d={k:v.copy() for k,v in o['d'].items()}; C=o['CB']; n=len(C); ids=np.unique(d['b']); 
    # camera order = image order; each camera i turned about the camera at the start of the bend, vertical = mean camera down
    cb=cen(d,np.arange(len(d['b']))); near=np.array([np.argmin(np.linalg.norm(C-c,axis=1)) for c in cb])
    up=-d['Rb'][:,1,:].mean(0); up/=np.linalg.norm(up)
    lim=int(frac*n); ang=np.radians(deg)*np.clip((lim-np.arange(n))/max(lim,1),0,1)   # first `lim` cameras turn progressively
    R=[np.eye(3)]*n; c2=C.copy()
    for i in range(min(lim,n-1)-1,-1,-1):
        R[i]=Ro.from_rotvec(up*ang[i]).as_matrix(); c2[i]=c2[i+1]+R[i]@(C[i]-C[i+1])
    R=np.array(R)
    d['XB']=np.einsum('nij,nj->ni',R[near],d['XB']-C[near])+c2[near]
    Rb=np.einsum('nij,nkj->nik',d['Rb'],R[near]); cb2=np.einsum('nij,nj->ni',R[near],cb-C[near])+c2[near]
    d['Rb']=Rb; d['tb']=-np.einsum('nij,nj->ni',Rb,cb2); return dict(o,d=d,CB=c2),R,c2
def detail(files):
    K,mode=4,"range"
    for p in files:
        o,cs=run(p,K,mode); r=o['rec']; S=o['S']
        why=None if S is None else sr.rigid_refusal(r)
        tag='-' if S is None else 'ACCEPT' if not why else 'refuse'
        t=o.get('truth'); e='' if t is None or S is None else 'err %.2fm %.0f° x%.2f'%dist(o['CB'],t,S,o['m'])
        print(os.path.basename(p)[2:-4],o.get('kind'),tag,{k:r.get(k) for k in('votes','rival','images_b','share')},e)
        for c in cs:
            if c is None: print('     .'); continue
            q=c['rec']; n=ra._votes(c['d'],ra.errors(c['d'],np.cbrt(np.linalg.det(S[:3,:3])),S[:3,:3]/np.cbrt(np.linalg.det(S[:3,:3])),S[:3,3])<ra.MAX_ERR) if S is not None else 0
            print('     ','*' if ok(c) else ' ','v%d r%d im%d sh%.2f'%(q['votes'],q['rival'],q['images_b'],q['share']),'for whole',n,'| to whole %.2fm %.0f° x%.2f'%dist(c['C'],S,c['S'],o['m']) if S is not None else '','' if t is None else '| to truth %.2fm %.0f°'%dist(c['C'],t,c['S'],o['m'])[:2])
def table(files):
    print('pair | now | right? | per setting: confident chunks, disagreeing pairs, largest agreeing group')
    for p in files:
        o=pickle.load(open(p,'rb')); r=o['rec']; t=o.get('truth'); S=o['S']; now='none' if S is None else 'refuse' if sr.rigid_refusal(r) else 'ACCEPT'
        e=dist(o['CB'],t,S,o['m']) if t is not None and S is not None else None
        s=[]
        for K in (3,4):
            for mode in ('range','equal'):
                _,cs=run(o,K,mode); s.append('%d%s %d/%d/%d'%(K,mode[0],*rules(o,cs)))
        print(os.path.basename(p)[2:-4],'|',now,r.get('votes'),r.get('share'),r.get('rival'),'|',o['kind'],'' if e is None else 'err %.2f %.0f°'%e[:2],'|',' ; '.join(s),flush=True)
def bends(files):
    rows=[]
    for p in files:
        o=pickle.load(open(p,'rb')); T=o['truth']
        for deg in (0,10,22):
            q,R,c2=bend(o,deg,1.); S,rec=ra.align(q['d'],q['CB'],q['m']); q.update(S=S,rec=rec); pt=o['CB']@T[:3,:3].T+T[:3,3]
            f=lambda S:np.linalg.norm(q['CB']@S[:3,:3].T+S[:3,3]-pt,axis=1)*o['m']
            # cameras with matches = where B touches A
            cb=cen(q['d'],np.arange(len(q['d']['b']))); near=np.unique([np.argmin(np.linalg.norm(q['CB']-c,axis=1)) for c in cb])
            for K in (3,4):
                _,cs=run(q,K,'range'); g=[c for c in cs if c and ok(c)]
                if not g: continue
                b=max(g,key=lambda c:c['rec']['votes']); rot=max([dist(q['CB'],x['S'],y['S'],o['m'])[1] for x,y in itertools.combinations(g,2)] or [np.nan])
                n,dis,ag=rules(q,cs); rows.append((deg,K,sr.rigid_refusal(rec) is None,np.median(f(S)[near]),np.median(f(b['S'])[near]),f(S).max(),f(b['S']).max(),rot,ag,dis))
    A=np.array(rows,float)
    for deg in (0,10,22):
        for K in (3,4):
            a=A[(A[:,0]==deg)&(A[:,1]==K)]; print('bend',deg,'K',K,'n',len(a),'accepted now',int(a[:,2].sum()),'| near-A err median whole/best chunk %.3f %.3f'%tuple(np.median(a[:,3:5],axis=0)),'| max err median %.2f %.2f'%tuple(np.median(a[:,5:7],axis=0)),'chunk max lower in',int((a[:,6]<a[:,5]).sum()),'| rot between chunks',np.round(np.sort(a[:,7]),1),'| >=3 agree & refused now',int(((a[:,8]>=3)&(a[:,2]==0)).sum()),'any disagree',int((a[:,9]>0).sum()))
if __name__=='__main__': dict(table=table,detail=detail,bend=bends)[sys.argv[1]](sys.argv[2:])
