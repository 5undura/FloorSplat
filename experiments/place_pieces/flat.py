"""auto_place.place on separately registered sections of BundleFusion apt0, with a first section that touches no other (a mirrored copy).
Env FLAT_WORK, COLMAP as in ../rigid_align and ../first_search. args: work folder. Error = against the registration of the whole flat."""
import sys,os,json,time; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src')); import numpy as np
from PIL import Image,ImageOps; from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import seam_register as sr, model as cm, rigid_align as ra, auto_place as ap
H=Path(os.environ['FLAT_WORK']); W=Path(sys.argv[1]); W.mkdir(parents=True,exist_ok=True); n1=os.environ.get('OMP_NUM_THREADS','1')
G={i.name:i.center for i in cm.read_model(H/'und/sparse').images.values()}; src,true,cam={},{},{}
for n,lo,le,mir in (('mirror',1000,1120,1),('a',1200,4400,0),('b',0,1120,0),('c',6800,1120,0)):
    d=H/'ind'/f'{lo}_{lo+le}'/'und'; sp,img=d/'sparse',d/'images'; m=cm.read_model(sp); I=list(m.images.values())
    if mir:
        F=np.diag([-1.,1,1]); img=W/'mi'; img.mkdir(exist_ok=True); sp=W/'mm'; sp.mkdir(exist_ok=True)
        for i in I: ImageOps.mirror(Image.open(d/'images'/i.name)).save(img/i.name,quality=95); i.q=Ro.from_matrix(F@i.R@F).as_quat()[[3,0,1,2]]; i.t=F@i.t
        for p in m.points.values(): p.xyz=F@p.xyz
        for c in m.cameras.values(): c.params[2]=c.width-c.params[2]
        cm.write_model(m,sp)
    else:
        C=np.array([i.center for i in I]); s,R,t=ra.umeyama(C,np.array([G[i.name] for i in I])); M=np.eye(4); M[:3,:3]=s*R; M[:3,3]=t; true[n]=M; cam[n]=C
    src[n]=sr.Source(n,sp,img)
t0=time.time(); x=lambda k:[f'--Feature{k}.use_gpu','0',f'--Feature{k}.num_threads',n1]
out=ap.place(list(src),src,os.environ.get('COLMAP','colmap'),W/'w',sr.Opts(max_images=60),dense=150,layout='layout' in sys.argv,extract_args=x('Extraction'),match_args=x('Matching'),
    log=lambda m:print(f'{time.time()-t0:.0f}s',m[:220],flush=True) if 'COLMAP' not in m.split('(')[0] else None)
A=out['a']['matrix']@np.linalg.inv(true['a']); s=np.cbrt(np.linalg.det(A[:3,:3]))
for n,o in out.items():
    e=None
    if n in cam and n!='a': P,Q=[(cam[n]@M[:3,:3].T+M[:3,3]) for M in (o['matrix'],A@true[n])]; e=np.linalg.norm(P-Q,axis=1)/s*100; e=[round(float(np.median(e)),1),round(float(e.max()),1)]
    print(json.dumps(dict(sec=n,source=o['source'],ref=o.get('ref'),group=o.get('beside_group'),err_cm=e)))
