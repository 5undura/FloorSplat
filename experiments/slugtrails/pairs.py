"""Placement without a plan, tried on single pairs of sections: every pair with registered cameras within 5 m of each other that look the same way
(within 60 degrees) on the reference. place() joins sections only to the group of the first one, so a whole-floor run may never try two others.
Run from the work folder. args: floor, project folder. Env COLMAP."""
import sys,json,os,time,itertools; F,P0=sys.argv[1:3]; sys.argv=['score',F,P0,'pairs']; from score import *; from floorsplat.colmap import seam_register as sr
names=sorted(d.name for d in (P/'sections').iterdir()); S={}
for n in names:
    I=sorted(cm.read_model(mdir(n)).images.values(),key=lambda i:i.name); C,R=cams(I); p,Rg=gt(n,[i.name for i in I]); S[n]=(C,R,p,Rg,fit(C,R,p,Rg)[0])
def near(a,b):
    d=np.linalg.norm(S[a][2][:,None]-S[b][2][None],axis=2); d[(S[a][3][:,:,2]@S[b][3][:,:,2].T)<.5]=99; return float(d.min())
T=[(a,b) for a,b in itertools.combinations(names,2) if near(a,b)<5]; print('pairs',[(a,b,round(near(a,b),1)) for a,b in T],flush=True)
if 'list' in os.environ.get('ONLY',''): sys.exit()
for a,b in T:
    t=time.time(); src={k:sr.Source(k,mdir(k),mdir(k).parents[1]/'images') for k in (a,b)}; w=Path(F+'_pairs')/f'{a}{b}'; w.mkdir(parents=True,exist_ok=True); why=[]
    r=ap.place([a,b],src,os.environ.get('COLMAP','colmap'),w,sr.Opts(max_images=60),dense=150,layout=True,log=lambda m:why.append(m) if 'not attached' in m else None)
    j=dict(a=a,b=b,near_m=round(near(a,b),1),source=r[b]['source'],search=r[b].get('search'))
    if r[b]['source'] in ('auto_images','auto_layout'):
        X=S[a][4]@np.linalg.inv(r[a]['matrix'])@r[b]['matrix']; C,_,p,_,own=S[b]; e=np.linalg.norm(C@X[:3,:3].T+X[:3,3]-p,axis=1)
        q=r[b].get('seam') or {}; j.update(method=q.get('method'),images=q.get('inliers'),err_m=[round(float(x),2) for x in (e.min(),np.median(e),e.max())],
          rot=round(float(np.degrees(Ro.from_matrix((own[:3,:3]/size(own)).T@X[:3,:3]/size(X)).magnitude())),1),size=round(size(X)/size(own),3))
    else: j['why']=[x.split('(COLMAP')[0].split('attached to')[-1].strip() for x in why]
    print(json.dumps({**j,'sec':round(time.time()-t)}),flush=True)
