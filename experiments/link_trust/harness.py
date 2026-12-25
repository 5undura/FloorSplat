"""Harness: sections with a reference, a start that is off on purpose, FloorSplat's link(), errors and signals."""
import sys, os, json, shutil, sqlite3, time, pickle; from pathlib import Path; import numpy as np
W=os.environ.get('FS',str(Path(__file__).resolve().parents[2])); sys.path[:0]=[W+'/src',W+'/experiments/slugtrails']   # FS = another checkout (the baseline)
from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import sfm_link as sl, model as cm
from floorsplat import plyio
H=Path.cwd(); BF=H.parent/'bf'     # work folder; bf = BundleFusion apt0 as registered in ../rigid_align
OUT=os.environ.get('OUT','res')
sys.argv,_a=['score','BE_2','.','none'],sys.argv
import score
sys.argv=_a
fit,size=score.fit,score.size
def slug(F,n):
    P=H/F/'p'; r=H/f'd/recordings/{F}_0'
    d=P/'sections'/n/'data'; m=cm.read_model(d/'sparse/0')
    T=np.load(r/'gt_aligned_camera/trajectory_transforms.npy'); tt=np.load(r/'gt_aligned_camera/trajectory_timestamps.npy'); ft=np.load(r/'rgb/camera-rgb_frame_timestamps.npy'); v=np.array(json.load(open(H/F/f'clips/{n}.json')))
    g={}
    for im in m.images.values():
        G=T[np.abs(tt-ft[v[int(Path(im.name).stem.split('_')[-1])]]).argmin()]; g[im.name]=(G[:3,3],G[:3,:3])
    return d,m,g
_G=None
def flat(n):
    global _G
    d=BF/'ind'/n/'und'; m=cm.read_model(d/'sparse')
    if _G is None: Z=np.array([[1.,0,0],[0,0,1],[0,-1,0]]); _G={i.name:(Z@i.center,Z@i.R.T) for i in cm.read_model(BF/'und/sparse').images.values()}
    return d,m,{i.name:_G[i.name] for i in m.images.values()}
def section(spec):
    """'BE_2/b', 'flat/0_4400:100-350' (images by order), 'BE_2/b' ..."""
    s,_,win=spec.partition(':'); F,n=s.split('/'); d,m,g=flat(n) if F=='flat' else slug(F,n)
    if F=='E2_2':                    # the images whose features exist (that run used data_clean)
        c=sqlite3.connect(f"file:{H.parent/'grp/E2_2_walk/p/link/db.db'}?mode=ro",uri=True); have={k.split('__',1)[1] for k, in c.execute('select name from images') if k.startswith(n+'__')}; c.close()
        m,_=cm.remove_images(m,{i.name for i in m.images.values()}-have)
    if win:
        a,b=map(int,win.split('-')); ims=sorted(m.images.values(),key=lambda i:sl.natural_key(i.name)); drop={i.name for k,i in enumerate(ims) if not a<=k<b}
        m,_=cm.remove_images(m,drop)
    ims=sorted(m.images.values(),key=lambda i:sl.natural_key(i.name)); C,R=score.cams(ims); p,Rg=np.array([g[i.name][0] for i in ims]),np.array([g[i.name][1] for i in ims])
    M,e,_=fit(C,R,p,Rg); return dict(data=d,model=m,names=[i.name for i in ims],p=p,Rg=Rg,M=M,own=e)
def perturb(x,dx=0,dy=0,yaw=0,s=1):
    c=x['p'].mean(0); a=np.radians(yaw); P=np.eye(4); P[:3,:3]=s*np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]); P[:3,3]=c-P[:3,:3]@c+[dx,dy,0]; return P@x['M']
def prep(x,n,work):
    d=work/'in'/n
    if not d.exists():
        d.mkdir(parents=True); os.symlink(x['data']/'images',d/'images'); (d/'sparse/0').mkdir(parents=True); cm.write_model(x['model'],d/'sparse/0')
    return d
def warp(x,bend=0,grow=0,fold=None):
    """Damage a section on purpose (building frame, z up). bend: degrees of slow turning over the whole path; grow: size drift over the path
    (0.05 = 5%); fold=(share, degrees[, metres]): from that share of the images on, turned at once (and moved along x of the walk)."""
    from copy import deepcopy
    m=deepcopy(x['model']); by={i.name:i for i in m.images.values()}; I=[by[k] for k in x['names']]; sl.move_model(m,x['M'])
    C=np.array([i.center for i in I]); R=np.array([i.R.T for i in I]); d=np.diff(C,axis=0,prepend=C[:1]); u=np.linalg.norm(d,axis=1).cumsum(); u=u/max(u[-1],1e-9)
    th=np.radians(bend*u); g=1+grow*u; jump=np.zeros(3)
    if fold: k=int(fold[0]*len(I)); th[k:]+=np.radians(fold[1])
    Z=Ro.from_rotvec(np.c_[0*th,0*th,th]).as_matrix(); st=np.einsum('nij,nj->ni',Z,d)*g[:,None]; st[0]=0
    if fold and len(fold)>2: w=C[-1]-C[0]; st[k]+=fold[2]*w/np.linalg.norm(w)
    N=C[0]+st.cumsum(0)
    for i,c,r in zip(I,N,Z@R): i.q=plyio.mat_to_quat(r.T[None])[0]; i.t=-r.T@c
    C2,R2=score.cams(I); M,e,_=fit(C2,R2,x['p'],x['Rg']); return {**x,'model':m,'M':M,'own':e}
class Stop(Exception): pass
def base(tag,X):
    w=H/'base'/tag
    if (w/'ready').exists(): return w
    shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True)
    fc,bp=sl.find_contacts,sl.broad_pairs; sl.find_contacts=lambda *a,**k:[]; sl.broad_pairs=lambda *a,**k:set(); al=sl._align_one
    def stop(*a,**k): raise Stop
    sl._align_one=stop
    try: sl.link([sl.SectionInput(n,prep(x,n,w),x['M']) for n,x in X.items()],w/'link',str(H/'colmap'),sl.LinkOpts(feature_gpu=False),log=lambda m:print('  base',m[:200],flush=True))
    except Stop: pass
    finally: sl.find_contacts,sl.broad_pairs,sl._align_one=fc,bp,al
    (w/'ready').write_text('ok'); return w
def errs(x,C): return np.linalg.norm(C-x['p'],axis=1)
def md(e): return [round(float(np.median(e)),3),round(float(np.percentile(e,90)),3),round(float(e.max()),3)]
def trial(name,tag,X,starts,ref,keep=False,group=None):
    out=H/OUT/f'{name}.pkl'
    if out.exists(): return
    b=base(tag,group or X); w=H/('run'+OUT)/name; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True)
    for f in ('img','img_all'): shutil.copytree(b/'link'/f,w/f,copy_function=os.link,symlinks=True)
    a=sqlite3.connect(b/'link/db.db'); c=sqlite3.connect(w/'db.db'); a.backup(c); a.close(); c.close(); (w/'features.done').write_text('ok')
    log=[]; t=time.time()
    rep=sl.link([sl.SectionInput(n,prep(x,n,w),starts[n]) for n,x in X.items()],w,str(H/'colmap'),sl.LinkOpts(ref=ref,feature_gpu=False,keep_work=False),log=lambda m:(log.append(m),print('  ',m[:260],flush=True)))
    IA=json.loads((w/'init_align.json').read_text()); J=cm.read_model(w/'building/sparse/0'); by={i.name:i for i in J.images.values()}
    r=dict(name=name,tag=tag,ref=ref,sec=round(time.time()-t),rep=rep,IA=IA,log=log,S={})
    for n,x in X.items():
        C0,R0=score.cams([{i.name:i for i in x['model'].images.values()}[k] for k in x['names']]); I=[by[f'{n}__{k}'] for k in x['names']]; C1,R1=score.cams(I)
        ap=lambda M:C0@M[:3,:3].T+M[:3,3]
        Mi=np.array(IA[n]['M']) if n in IA else starts[n]
        r['S'][n]=dict(p=x['p'],Rg=x['Rg'],C0=C0,R0=R0,C1=C1,R1=R1,start=starts[n],init=Mi,M=np.array(rep['sections'][n]['matrix_4x4']),e_own=md(x['own']),e_start=md(errs(x,ap(starts[n]))),e_init=md(errs(x,ap(Mi))),e_final=md(errs(x,C1)),e_own_after=md(fit(C1,R1,x['p'],x['Rg'])[1]))
    # tracks: within / across sections, and which section pairs
    sec={i.id:i.name.split('__')[0] for i in J.images.values()}; r['tr']=[(len({int(q) for q in p.track[:,0]}),tuple(sorted({sec[int(q)] for q in p.track[:,0]})),float(p.error) if hasattr(p,'error') else 0) for p in J.points.values()]
    out.parent.mkdir(exist_ok=True); pickle.dump(r,open(out,'wb'))
    print(name,f"{r['sec']} s",{n:{k:s[k] for k in s if k.startswith('e_')} for n,s in r['S'].items()},{n:(q['fit'],q['vs_start']) for n,q in rep['sections'].items()},flush=True)
    if not keep: shutil.rmtree(w)
MX=2147483647
def _pairs(c): return [(p,(p-p%MX)//MX,p%MX) for p, in c.execute('select pair_id from two_view_geometries')]
def base_e2(X):
    """E2: features and matches inside the sections from a finished link run of the same sections (default settings); matches between sections removed."""
    w=H/'base/E2'
    if (w/'ready').exists(): return w
    shutil.rmtree(w,ignore_errors=True); (w/'link').mkdir(parents=True); src=H.parent/'grp/E2_2_walk/p/link'
    a=sqlite3.connect(f'file:{src}/db.db?mode=ro',uri=True); c=sqlite3.connect(w/'link/db.db'); a.backup(c); a.close()
    s={i:n.split('__')[0] for i,n in c.execute('select image_id,name from images')}
    bad=[(p,) for p,i,j in _pairs(c) if s[i]!=s[j]]; bad+=[(p,) for p, in c.execute('select pair_id from matches') if s[(p-p%MX)//MX]!=s[p%MX]]
    for t in ('matches','two_view_geometries'): c.executemany(f'delete from {t} where pair_id=?',bad)
    c.commit(); print('E2 pairs between sections removed',len(set(bad)),'left',c.execute('select count(*) from two_view_geometries').fetchone()); c.close()
    _imgs(w/'link',X); (w/'ready').write_text('ok'); return w
def _imgs(l,X):
    for n,x in X.items():
        for k in x['names']:
            for d in (l/'img'/f'{n}_cam1',l/'img_all'):
                d.mkdir(parents=True,exist_ok=True); os.link(os.path.realpath(x['data']/'images'/k),d/f'{n}__{k}')
def base_parts(tag,parent,sec,X):
    """Parts of one section: the parent's features and matches under new names (an image in both parts gets two rows, not matched to each other yet)."""
    w=H/'base'/tag
    if (w/'ready').exists(): return w
    shutil.rmtree(w,ignore_errors=True); (w/'link').mkdir(parents=True); c=sqlite3.connect(w/'link/db.db'); a=sqlite3.connect(f'file:{parent}/link/db.db?mode=ro',uri=True)
    for q, in a.execute("select sql from sqlite_master where sql not null and name!='sqlite_sequence'").fetchall(): c.execute(q)
    c.execute(f"PRAGMA user_version={a.execute('PRAGMA user_version').fetchone()[0]}"); c.execute(f"PRAGMA application_id={a.execute('PRAGMA application_id').fetchone()[0]}")
    old={n:(i,k) for i,n,k in a.execute('select image_id,name,camera_id from images')}; nid=0
    ins=lambda t,r: c.execute(f"insert into {t} values ({','.join('?'*len(r))})",r)
    P=_pairs(a); pm={p for p, in a.execute('select pair_id from matches')}
    for ci,(n,x) in enumerate(X.items(),1):
        ids=sorted((*old[f'{sec}__{k}'],k) for k in x['names']); cam=a.execute('select * from cameras where camera_id=?',(ids[0][1],)).fetchone()
        ins('cameras',(ci,*cam[1:])); ins('rigs',(ci,ci,0)); mp={}
        for i,_,k in ids:
            nid+=1; mp[i]=nid; ins('images',(nid,f'{n}__{k}',ci)); ins('frames',(nid,ci)); ins('frame_data',(nid,nid,ci,0))
            for t in ('keypoints','descriptors'): ins(t,(nid,*a.execute(f'select * from {t} where image_id=?',(i,)).fetchone()[1:]))
        for p,i,j in P:
            if i in mp and j in mp:
                q=mp[i]*MX+mp[j]; ins('two_view_geometries',(q,*a.execute('select * from two_view_geometries where pair_id=?',(p,)).fetchone()[1:]))
                if p in pm: ins('matches',(q,*a.execute('select * from matches where pair_id=?',(p,)).fetchone()[1:]))
    c.commit(); print(tag,'images',nid,'pairs',c.execute('select count(*) from two_view_geometries').fetchone()); c.close(); a.close(); _imgs(w/'link',X); (w/'ready').write_text('ok'); return w
