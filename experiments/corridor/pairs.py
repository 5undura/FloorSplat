"""auto_place on pairs of sections against the reference. Env COLMAP. args: first|dense [13d:17c,...] [tag]."""
import os,json,time,shutil,itertools,sys; from gt import *
from floorsplat.colmap import auto_place as ap, seam_register as sr
names=[d.name for d in sorted(P.iterdir()) if (mdir(d.name)[0]/'images.bin').exists()]
import pickle; from floorsplat.colmap import rigid_align as ra; cur=[0,0,0]; _al=ra.align
def al(d,CB,m=1.,**k):
    S,rec=_al(d,CB,m,**k); cur[2]+=1; pickle.dump((d,CB,m,S,rec),open(f'w/d/{cur[0]}_{cur[1]}_{mode}{cur[2]}.pkl','wb')); return S,rec
ra.align=al; mode=sys.argv[1]; names=[n for n in names if n not in('v16b','v18a')]; J=f'w/pairs_{mode}{sys.argv[3] if len(sys.argv)>3 else str()}.jsonl'; open(J,'a').close(); X,n,r=handeye(names); print('hand-eye',n,np.degrees(r),flush=True); os.makedirs('w/d',exist_ok=True); out=open(J,'a'); done={(j['a'],j['b']) for j in map(json.loads,open(J))}
T=[(a,b) for a,b in itertools.combinations(names,2) if a[:3]==b[:3]]+[(a,b) for a,b in [('v13d','v17a'),('v13d','v17b'),('v13d','v17c'),('v13d','v16b'),('v13d','v16e'),('v16e','v17b'),('v16e','v17c'),('v13e','v16b'),('v18a','v19a'),('v18d','v19a'),('v19a','v17b'),('v18a','v13a')] if a in names and b in names]
if len(sys.argv)>2: T=[tuple('v'+x for x in t.split(':')) for t in sys.argv[2].split(',')]
for a,b in T:
    if (a,b) in done: continue
    cur[:]=[a,b,0]
    src={k:sr.Source(k,*mdir(k)) for k in (a,b)}; w=Path('w/work_'+mode+(sys.argv[3] if len(sys.argv)>3 else '')); shutil.rmtree(w,ignore_errors=True); w.mkdir(); t=time.time(); L=[]
    o=ap.place([a,b],src,os.environ.get('COLMAP','colmap'),w,sr.Opts(max_images=60),dense=150 if mode=='dense' else 0,layout=mode=='dense',log=L.append)
    r=o[b]; j=dict(a=a,b=b,source=r['source'],search=r.get('search'),sec=round(time.time()-t))
    ri=(r.get('seam') or {}); j['method']=ri.get('method'); j['inl']=ri.get('inliers'); j['rigid']={k:v for k,v in (ri.get('rigid') or {}).items() if k in('votes','share','rival','images_b','spread_m')}
    if a[:3]==b[:3]:
        sa,Ga,ta,ea,_,Ca,pa=fit(a,X); sb,Gb,tb,eb,_,Cb,pb=fit(b,X); d=np.linalg.norm(pa[:,None]-pb[None],axis=2); j['gap']=round(float(d.min()),2)
        if r['source'] in('auto_images','auto_layout'):
            S=np.linalg.inv(o[a]['matrix'])@r['matrix']; q=Cb@S[:3,:3].T+S[:3,3]; q=sa*q@Ga.T+ta; e=np.linalg.norm(q-pb,axis=1); s=np.cbrt(np.linalg.det(S[:3,:3]))
            j['err_m']=[round(float(x),2) for x in (e.min(),np.median(e),e.max())]; j['rot']=round(float(np.degrees(Ro.from_matrix(Gb.T@Ga@S[:3,:3]/s).magnitude())),1); j['size']=round(float(s*sa/sb),3)
    j['why']=[l for l in L if 'not attached' in l or 'candidate' in l or 'confirm' in l][-4:]
    print(json.dumps(j),flush=True); out.write(json.dumps(j)+'\n'); out.flush()
