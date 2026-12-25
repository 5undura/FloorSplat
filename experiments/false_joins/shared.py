"""One COLMAP database for all sections: features and 3D points of each section once, then only the image pairs between two sections.
Same steps as seam_register.align_pair up to rigid_align. args: prep [names] | pairs <list file: a b f|d|fd>.
Env FJ = work folder with BE_2_walk/p, E2_2_walk/p (../slugtrails), w/p (../corridor), apt/<from_to>/{sparse,images} (flat sections of ../rigid_align); COLMAP."""
import sys,os,json,time,pickle,sqlite3,shutil,subprocess; from pathlib import Path; import numpy as np
from floorsplat.colmap import model as cm, seam_register as sr, rigid_align as ra, database, auto_place as ap
H=Path(os.environ['FJ']); EX=os.environ.get('COLMAP','colmap'); O=H/'sh'; O.mkdir(exist_ok=True); DB=O/'all.db'
R=dict(x.split('=') for x in os.environ.get('FLOORS','BE=BE_2_walk E2=E2_2_walk').split())       # held-out floors: FLOORS='PS=PS_2_walk B0=BE_0_walk ...'
ls=lambda d:sorted(d.iterdir()) if d.exists() else []
def src(n):
    if n[:3]=='ap.': d=H/'apt'/n[3:]; return sr.Source(n,d/'sparse',d/'images')
    d=(H/R[n[:2]]/'p/sections'/n[3:]) if n[:2] in R else H/'w/p/sections'/n
    d=d/'data_clean' if (d/'data_clean/sparse/0').exists() else d/'data'; return sr.Source(n,d/'sparse/0',d/'images')
NAMES=[f'{k}.{p.name}' for k,v in R.items() for p in ls(H/v/'p/sections')]+[p.name for p in ls(H/'w/p/sections')]+[f'ap.{p.name}' for p in ls(H/'apt')]
def col(*a):
    with open(O/'colmap.log','a') as f: subprocess.run([EX,*map(str,a)],stdout=f,stderr=f,check=True)
def sel(n,k): return sr.sample_even(n,k)
def im(n,f): return f'{n}__{sr.flat(f)}'
def load(n):
    m=cm.read_model(src(n).model_dir); na,Rw,C,cid=sr.cam_table(m); return m,na,Rw,C,cid
def frame(n):
    m=load(n)[0]; return ap.section_frame(m)
def forget(n):
    """Take a half-done section out of the database: features made later would get a second camera."""
    if not DB.exists(): return
    with sqlite3.connect(DB) as c:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='images'").fetchone(): return
        I=[(i,k) for i,k,m in c.execute('SELECT image_id,camera_id,name FROM images') if m.startswith(n+'__')]
        for i,_ in I:
            for t,k in (('keypoints','image_id'),('descriptors','image_id'),('frame_data','data_id'),('frames','frame_id'),('images','image_id')): c.execute(f'DELETE FROM {t} WHERE {k}=?',(i,))
            for t in ('matches','two_view_geometries'): c.execute(f'DELETE FROM {t} WHERE pair_id/{ra.MAX_ID}=? OR pair_id%{ra.MAX_ID}=?',(i,i))
        for k in {k for _,k in I}: c.execute('DELETE FROM rigs WHERE rig_id=?',(k,)); c.execute('DELETE FROM cameras WHERE camera_id=?',(k,))
def prep(n):
    if (O/n/'frame.json').exists(): return
    forget(n); t=time.time(); shutil.rmtree(O/n,ignore_errors=True); (O/n/'img').mkdir(parents=True); m,na,Rw,C,cid=load(n); assert len(set(cid))==1; cam=m.cameras[cid[0]]
    U=sorted(set(sel(len(na),60))|set(sel(len(na),150)))
    for i in U: os.link(src(n).image_dir/na[i],O/n/'img'/im(n,na[i]))
    col('feature_extractor','--database_path',DB,'--image_path',O/n/'img','--ImageReader.single_camera','1','--ImageReader.camera_model',cm.CAM_NAMES[cam.model])
    ids=database.read_images(DB); dc=ids[im(n,na[U[0]])][1]; sr.set_camera(DB,dc,cam); by={i.name:i for i in m.images.values()}
    L=set()
    for k in (60,150):
        s=sel(len(na),k)
        for i in range(len(s)):
            for j in range(i+1,min(len(s),i+1+sr.PAIR_K_AA)): L.add((s[i],s[j]))
    (O/n/'pairs.txt').write_text(''.join(f'{im(n,na[i])} {im(n,na[j])}\n' for i,j in sorted(L)))
    col('matches_importer','--database_path',DB,'--match_list_path',O/n/'pairs.txt','--match_type','pairs')
    for tag,k in (('f',60),('d',150)):
        I={}
        for i in sel(len(na),k):
            x=by[na[i]]; q=ids[im(n,na[i])][0]; I[q]=cm.Image(q,np.asarray(x.q,float),np.asarray(x.t,float),dc,im(n,na[i]))
        cm.write_model(cm.Model({dc:cm.Camera(dc,cam.model,cam.width,cam.height,np.asarray(cam.params,float))},I,{}),O/n/f'init_{tag}'); (O/n/f'tri_{tag}').mkdir()
        # a database with only this set's pairs, as align_pair would have (the other set's pairs would add points)
        col('point_triangulator','--database_path',DB,'--image_path',O/n/'img','--input_path',O/n/f'init_{tag}','--output_path',O/n/f'tri_{tag}','--clear_points','1','--refine_intrinsics','0','--Mapper.ba_refine_focal_length','0','--Mapper.ba_refine_extra_params','0')
    M,rec=frame(n); (O/n/'frame.tmp').write_text(json.dumps(dict(M=M.tolist(),rec={k:str(v) for k,v in rec.items()}))); (O/n/'frame.tmp').rename(O/n/'frame.json')      # last: marks the section as done
    print(n,len(na),len(U),round(time.time()-t),'s',flush=True)
def pts(n,t,_c={}):
    if (n,t) not in _c:
        if len(_c)>8: _c.clear()
        _c[n,t]=cm.read_model(O/n/f'tri_{t}')
    return _c[n,t]
def judge(S,rec):
    if S is None or 'votes' not in rec: return rec.get('reason','?')
    why=sr.rigid_refusal(rec) or ''
    if rec['resid_cm']['rms']>5: why+=' resid'
    if rec['spread_m']<ap.MIN_SPREAD_ENDS: why+=' spread'
    return why
def pair(a,b,modes='fd'):
    for t in modes:
        f=O/'res'/f'{a}~{b}~{t}.pkl'
        if f.exists(): continue
        t0=time.time(); k=60 if t=='f' else 150; na,nb=load(a)[1],load(b)[1]; ia,ib=sel(len(na),k),sel(len(nb),k)
        (O/'p.txt').write_text(''.join(f'{im(a,na[i])} {im(b,nb[j])}\n' for i in ia for j in ib)); col('matches_importer','--database_path',DB,'--match_list_path',O/'p.txt','--match_type','pairs')
        tm=time.time()-t0; A,B=pts(a,t),pts(b,t); CB=load(b)[3]; sA=float(np.cbrt(np.linalg.det(np.array(json.load(open(O/a/'frame.json'))['M'])[:3,:3])))
        d=ra.correspondences(DB,A,B); S,rec=ra.align(d,CB,sA); why=judge(S,rec)
        with sqlite3.connect(DB) as c:
            A_,B_=set(A.images),set(B.images); n=[]
            for p,r in c.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=15'):
                i2=p%ra.MAX_ID; i1=(p-i2)//ra.MAX_ID
                if (i1 in A_ and i2 in B_): n.append((i1,i2,r))
                elif (i2 in A_ and i1 in B_): n.append((i2,i1,r))
        g=f.with_suffix('.tmp'); g.write_bytes(pickle.dumps(dict(a=a,b=b,t=t,d=d,S=S,rec=rec,why=why,tvg=n,sA=sA))); g.rename(f)
        print(json.dumps(dict(a=a,b=b,t=t,ok=not why,why=why[:90],**{x:rec.get(x) for x in('matches','votes','share','rival','images_b','images_a','spread_m')},tvg=len(n),match_s=round(tm),s=round(time.time()-t0))),flush=True)
if __name__=='__main__':
    (O/'res').mkdir(exist_ok=True)
    if sys.argv[1]=='prep':
        for n in sys.argv[2:] or NAMES: prep(n)
    else:
        for l in open(sys.argv[2]):
            a,b,t=l.split(); pair(a,b,t)
