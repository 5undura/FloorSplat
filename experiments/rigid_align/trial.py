"""align_pair on two sections registered independently, against the registration of the whole flat.
args: first frame of A, first frame of B, ends-60|even-60|even-150, [mir = B mirrored: no right answer exists]"""
import sys, os, json, time, shutil; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'src'))
from pathlib import Path; import numpy as np
from PIL import Image, ImageOps
from floorsplat.colmap import seam_register as sr, model as cm, rigid_align as ra
H=Path(os.environ['FLAT_WORK']); a,b,cfg=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; mir='mir' in sys.argv
G={im.name:im.center for im in cm.read_model(H/'und/sparse').images.values()}     # whole flat, metres
def load(lo,hi):
    d=H/'ind'/f'{lo}_{hi}'/'und'; m=cm.read_model(d/'sparse'); n=[im.name for im in m.images.values()]; C=np.array([im.center for im in m.images.values()])
    T=np.array([G[x] for x in n]); s,R,t=ra.umeyama(C,T); M=np.eye(4); M[:3,:3]=s*R; M[:3,3]=t
    e=np.linalg.norm(C@M[:3,:3].T+t-T,axis=1); return d,M,C,np.median(e),e.max()
dA,MA,CA,ea,_=load(a,a+4400); dB,MB,CB,eb,_=load(b,b+1120)
r=H/'runs_ind'/f'{a}_{b}_{cfg}{"_mir" if mir else ""}'; shutil.rmtree(r,ignore_errors=True); r.mkdir(parents=True)
srcB=sr.Source('B',dB/'sparse',dB/'images')
if mir:
    (r/'mi').mkdir(); (r/'mm').mkdir(); m=cm.read_model(dB/'sparse'); F=np.diag([-1.,1,1]); from scipy.spatial.transform import Rotation as Ro
    for im in m.images.values():
        ImageOps.mirror(Image.open(dB/'images'/im.name)).save(r/'mi'/im.name,quality=95); R=F@im.R@F; im.t=F@im.t; q=Ro.from_matrix(R).as_quat(); im.q=q[[3,0,1,2]]
    for c in m.cameras.values(): c.params[2]=c.width-c.params[2]
    cm.write_model(cm.Model(m.cameras,m.images,{}),r/'mm'); srcB=sr.Source('B',r/'mm',r/'mi')
sel,n=cfg.split('-'); t=time.time(); th=os.environ.get('TH','2')
s0=np.cbrt(np.linalg.det(MB[:3,:3]))*1.2
S,rec=sr.align_pair(os.environ.get('COLMAP','colmap'),sr.Source('A',dA/'sparse',dA/'images'),srcB,MA,np.diag([s0]*3+[1.]),r/'w',sr.Opts(max_images=int(n),select=sel,min_spread=.25),
  extract_args=['--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads',th],match_args=['--FeatureMatching.use_gpu','0','--FeatureMatching.num_threads',th])
o=dict(a=a,b=b,cfg=cfg,mir=mir,sec=round(time.time()-t),ok=S is not None,method=rec.get('method','old'),own_err=[round(float(ea),3),round(float(eb),3)],rigid={k:v for k,v in rec.get('rigid',{}).items() if k in('votes','rival','images_a','images_b','share','err','spread_m','resid_cm','matches','reason')},reason=(rec.get('reason')or'').split(' (COL')[0])
if S is not None and not mir:
    e=np.linalg.norm((CB@S[:3,:3].T+S[:3,3])@MA[:3,:3].T+MA[:3,3]-(CB@MB[:3,:3].T+MB[:3,3]),axis=1); o.update(err_med=round(float(np.median(e)),3),err_max=round(float(e.max()),3))
if S is not None and not mir and S is not None: pass
print(json.dumps(o),flush=True); shutil.rmtree(r/'w',ignore_errors=True) if 'KEEP' not in os.environ else None
