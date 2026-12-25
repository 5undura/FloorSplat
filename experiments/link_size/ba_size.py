"""Link's joint step (triangulate, bundle adjust, twice, as sfm_link.link does it) from the vote's placement, on the images and matches of
../false_joins. Size and position error against the reference before and after. args: folder of ../false_joins, a~b~t ... ; env FJ, COLMAP, OUT"""
import os,sys; sys.path.insert(0,sys.argv[1]); from ev import truth,T,size
import pickle,sqlite3,subprocess,shutil,json,time; from pathlib import Path; import numpy as np
from floorsplat.colmap import model as cm, runner, rigid_align as ra, sfm_link as sl; from ref import sim
MX=ra.MAX_ID; EX=os.environ['COLMAP']; H=Path.cwd(); OUT=Path(os.environ['OUT']); RF=os.environ.get('RF')      # RF: folder of refocal.py's models; the third part of a key is then the focal length
def subdb(dst,ids):
    a=sqlite3.connect(f'file:{H}/sh/all.db?mode=ro',uri=True); c=sqlite3.connect(dst); ids=set(ids)
    for q, in a.execute("select sql from sqlite_master where sql not null and name!='sqlite_sequence'").fetchall(): c.execute(q)
    for p in ('user_version','application_id'): c.execute(f"PRAGMA {p}={a.execute(f'PRAGMA {p}').fetchone()[0]}")
    def put(t,rows):
        rows=list(rows)
        if rows: c.executemany(f"insert into {t} values ({','.join('?'*len(rows[0]))})",rows)
    for t in ('cameras','rigs'): put(t,a.execute(f'select * from {t}'))
    q=','.join(map(str,ids)); put('images',a.execute(f'select * from images where image_id in ({q})')); put('keypoints',a.execute(f'select * from keypoints where image_id in ({q})'))
    put('frames',a.execute(f'select * from frames where frame_id in (select frame_id from frame_data where data_id in ({q}))')); put('frame_data',a.execute(f'select * from frame_data where data_id in ({q})'))
    lo,hi=min(ids),max(ids); P=[p for p, in a.execute('select pair_id from two_view_geometries where pair_id between ? and ? and rows>0',(lo*MX,(hi+1)*MX)) if p%MX in ids and (p-p%MX)//MX in ids]
    for k in range(0,len(P),500): put('two_view_geometries',a.execute(f"select * from two_view_geometries where pair_id in ({','.join(map(str,P[k:k+500]))})"))
    c.commit(); c.close(); a.close(); return len(P)
def one(key):
    out=OUT/f'{key}.json'
    if out.exists(): print(out.read_text()); return
    a,b,t=key.split('~'); r=None if RF else pickle.load(open(f'sh/res/{key}.pkl','rb')); w=OUT/key; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); t0=time.time()
    A,B=(cm.read_model(Path(os.environ['RF'])/f'{n}_{t}/m') for n in(a,b)) if RF else (cm.read_model(f'sh/{n}/tri_{t}') for n in(a,b)); n=subdb(w/'db.db',[*A.images,*B.images]); own={}
    S,rec=ra.align(ra.correspondences(w/'db.db',A,B),np.array([i.center for i in B.images.values()]),float(json.load(open(f'sh/{a}/frame.json'))['rec']['scale'])) if RF else (r['S'],r['rec'])
    img=w/'img'; img.mkdir()
    for s,m in ((a,A),(b,B)):
        for i in m.images.values(): os.link(H/f'sh/{s}/img/{i.name}',img/i.name); own[i.id]=(s,i.center.copy(),i.R.T.copy())
    sl.move_model(B,S); I={}
    for m in (A,B):
        for i in m.images.values(): I[i.id]=cm.Image(i.id,i.q,i.t,i.camera_id,i.name)
    cm.write_model(cm.Model({**A.cameras,**B.cameras},I,{}),w/'init')
    def col(op,*x): (w/x[-1]).mkdir(); subprocess.run([EX,op,*map(str,x[:-1]),'--output_path',str(w/x[-1])],check=True,stdout=open(w/'log','a'),stderr=subprocess.STDOUT)
    tri=lambda i,o,c:col('point_triangulator','--database_path',w/'db.db','--image_path',img,'--input_path',w/i,'--clear_points',c,*sl.TRI_ARGS,o)
    ba=lambda i,o:col('bundle_adjuster','--input_path',w/i,'--BundleAdjustment.refine_focal_length','0','--BundleAdjustment.refine_principal_point','0','--BundleAdjustment.refine_extra_params','0',*runner.BA_STOP,o)
    tri('init','tri1','1'); sh=sum(1 for p in cm.read_model(w/'tri1').points.values() if len({own[int(i)][0] for i in np.asarray(p.track)[:,0]})>1); ba('tri1','ba1'); tri('ba1','tri2','0'); ba('tri2','ba2')
    J=cm.read_model(w/'ba2'); C={s:(np.array([own[i][1] for i in own if own[i][0]==s]),np.array([J.images[i].center for i in own if own[i][0]==s])) for s in(a,b)}
    M={}
    for s in(a,b): q=sim(*C[s]); m=np.eye(4); m[:3,:3]=q[0]*q[1]; m[:3,3]=q[2]; M[s]=m
    S2=np.linalg.inv(M[a])@M[b]; e0,e1=truth(dict(a=a,b=b,S=S)),truth(dict(a=a,b=b,S=S2))
    o=dict(key=key,pairs=n,shared=sh,votes=rec['votes'],a_per_b0=round(size(S),4),a_per_b1=round(size(S2),4),size0=round(float(np.log(e0['size'])),4),size1=round(float(np.log(e1['size'])),4),m0=round(e0['m'],3),m1=round(e1['m'],3),rot0=round(e0['rot'],2),rot1=round(e1['rot'],2),sec=round(time.time()-t0)); out.write_text(json.dumps(o)); print(json.dumps(o),flush=True); shutil.rmtree(w)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for k in sys.argv[2:]: one(k)
