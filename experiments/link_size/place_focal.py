"""Placement's vote after both sections were adjusted alone with the common focal length (as link step 3b does), on the images and matches of
../false_joins. Three versions of every section: as registered (sh/<n>/tri_<t>), adjusted again with its own focal length, adjusted again with the
common one. args: folder of ../false_joins, groups | sections <n>~<t>~<own|same|both> ... | votes. env FJ, OUT.
"same" = the middle of the sections of its project; "both" = SlugTrails' two buildings taken as one project, for pairs across them."""
import os,sys; sys.path.insert(0,sys.argv[1]); import ev
import glob,json,pickle,shutil,sqlite3,subprocess,time; from pathlib import Path; import numpy as np
from floorsplat.colmap import model as cm, runner, rigid_align as ra, sfm_link as sl
from shared import judge,load,NAMES
from ba_size import subdb
EX=os.environ['COLMAP']; H=Path.cwd(); OUT=Path(os.environ['OUT']); OUT.mkdir(exist_ok=True)
SETS={'BE':'same','E2':'same','v':'same','ap':'same',('BE','E2'):'both'}
def groups():
    R={}
    for k,tag in SETS.items():
        M={n:cm.Model(cm.read_cameras(H/f'sh/{n}/tri_d'),{},{}) for n in NAMES if n.startswith(k) and (H/f'sh/{n}/tri_d').exists()}
        G=sl.focal_groups(M); R.update({(n,tag):f for n,f in G.items()}); print(k,{n:(round(sl._focal(next(iter(m.cameras.values()))),1),round(G[n],1) if n in G else None) for n,m in M.items()})
    return R
def section(n,t,tag,f):
    d=OUT/f'{n}~{t}~{tag}'
    if (d/'rec.json').exists(): return
    t0=time.time(); shutil.rmtree(d,ignore_errors=True); d.mkdir(); old=cm.read_model(H/f'sh/{n}/tri_{t}'); subdb(d/'db.db',list(old.images)); t1=time.time()
    cam=old.cameras if f is None else sl.with_focal(old,f); cur='0'
    cm.write_model(cm.Model(cam,{i.id:cm.Image(i.id,i.q,i.t,i.camera_id,i.name) for i in old.images.values()},{}),d/'0')
    def run(op,o,*x): (d/o).mkdir(); subprocess.run([EX,op,*map(str,x),'--output_path',str(d/o)],check=True,stdout=open(d/'log','a'),stderr=subprocess.STDOUT)
    for k in range(3):
        run('point_triangulator',f't{k}','--database_path',d/'db.db','--image_path',H/f'sh/{n}/img','--input_path',d/cur,'--clear_points','1',*sl.TRI_ARGS); cur=f'b{k}'
        run('bundle_adjuster',cur,'--input_path',d/f't{k}',*sum((['--BundleAdjustment.refine_'+q,'0'] for q in('focal_length','principal_point','extra_params')),[]),*runner.BA_STOP)
    m=cm.read_model(d/cur); I=[i for i in m.images if i in old.images]; a,b=[m.images[i] for i in I],[old.images[i] for i in I]; size=float(np.linalg.norm(np.ptp([i.center for i in b],axis=0)))
    M,_=sl.fit_sim3([i.R for i in a],[i.center for i in a],[i.R for i in b],[i.center for i in b],pos_tol=.1*size); sl.move_model(m,M)      # back onto its own old poses, as link does
    mv=np.linalg.norm(np.array([m.images[i].center for i in I])-np.array([i.center for i in b]),axis=1)/size
    (d/'m').mkdir(); cm.write_model(m,d/'m'); [shutil.rmtree(d/x) for x in('0','t0','t1','t2','b0','b1','b2')]; (d/'db.db').unlink()
    r=dict(n=n,t=t,tag=tag,focal=f,found=sl._focal(next(iter(old.cameras.values()))),images=len(old.images),kept=len(I),points=[len(old.points),len(m.points)],moved=float(np.median(mv)),sec=round(time.time()-t1,1)); (d/'rec.json').write_text(json.dumps(r)); print(json.dumps(r),flush=True)
def votes(R):
    res=OUT/'votes.pkl'; L=pickle.load(open(res,'rb')) if res.exists() else {}; DB=H/'sh/all.db'
    for f in sorted(glob.glob('sh/res/*.pkl')):
        k=Path(f).stem; r=pickle.load(open(f,'rb')); a,b,t=r['a'],r['b'],r['t']; tag='both' if {a[:2],b[:2]}=={'BE','E2'} else 'same'
        if not {(a,tag),(b,tag)}&set(R): continue
        for v in('was','own',tag):
            if (k,v) in L: continue
            def m(n): return cm.read_model(H/f'sh/{n}/tri_{t}' if v=='was' or (n,tag) not in R else OUT/f'{n}~{t}~{v}/m')
            S,rec=ra.align(ra.correspondences(DB,m(a),m(b)),load(b)[3],r['sA']); L[k,v]=dict(a=a,b=b,t=t,S=S,rec=rec,why=judge(S,rec),both=(a,tag) in R and (b,tag) in R)
        pickle.dump(L,open(res,'wb')); print(k,flush=True)
if __name__=='__main__':
    R=groups()
    if sys.argv[2]=='sections':
        for x in sys.argv[3:]: n,t,tag=x.split('~'); section(n,t,tag,None if tag=='own' else R[n,tag])
    if sys.argv[2]=='votes': votes(R)
