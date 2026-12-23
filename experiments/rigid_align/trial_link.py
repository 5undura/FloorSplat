"""The link stage's first alignment (steps 1 to 4), rigid and image by image on the same matches.
args: first frame of A, first frame of B, [start error in m, in degrees]. REUSE=1: keep the matches, rigid way only."""
import sys, os, json, time, shutil; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'src'))
from pathlib import Path; import numpy as np
from floorsplat.colmap import sfm_link as sl, model as cm, rigid_align as ra
H=Path(os.environ['FLAT_WORK']); a,b=int(sys.argv[1]),int(sys.argv[2]); dx=float(sys.argv[3]) if len(sys.argv)>3 else .5; dy=float(sys.argv[4]) if len(sys.argv)>4 else 8
G={im.name:im.center for im in cm.read_model(H/'und/sparse').images.values()}
def load(lo,hi):
    d=H/'ind'/f'{lo}_{hi}'/'und'
    m=cm.read_model(d/'sparse'); C=np.array([im.center for im in m.images.values()]); T=np.array([G[im.name] for im in m.images.values()])
    s,R,t=ra.umeyama(C,T); M=np.eye(4); M[:3,:3]=s*R; M[:3,3]=t
    if not (d/'sparse/0').exists():
        (d/'sparse/0').mkdir(); [shutil.copy(d/'sparse'/f,d/'sparse/0') for f in ('cameras.bin','images.bin','points3D.bin')]
    return d,M,C
dA,MA,CA=load(a,a+4400); dB,MB,CB=load(b,b+1120)
c=(CB@MB[:3,:3].T+MB[:3,3]).mean(0); an=np.radians(dy); Rz=np.array([[np.cos(an),-np.sin(an),0],[np.sin(an),np.cos(an),0],[0,0,1]])
P=np.eye(4); P[:3,:3]=1.1*Rz; P[:3,3]=c-1.1*Rz@c+np.array([dx,0,0])
class Stop(Exception): pass
w=H/'link'/f'{a}_{b}'; 0 if os.environ.get('REUSE') else shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True,exist_ok=True)
_col=sl.Colmap.__call__
T={}
def call(self,op,*args,**k):
    if op=='bundle_adjuster' or (op=='point_triangulator' and any('full' in Path(str(x)).parts for x in args)): raise Stop
    if op in('feature_extractor',): args+=('--FeatureExtraction.num_threads',os.environ.get('TH','3'))
    if op=='matches_importer': args+=('--FeatureMatching.num_threads',os.environ.get('TH','3'))
    t=time.time(); r=_col(self,op,*args,**k); T[op]=T.get(op,0)+time.time()-t; return r
sl.Colmap.__call__=call
old=ra.linked_images
_al=ra.align; K=[0]
def al(d,C,*x,**k):
    M,rec=_al(d,C,*x,**k); K[0]+=1
    if M is not None and d:
        e=np.linalg.norm(C@M[:3,:3].T+M[:3,3]-(C@MB[:3,:3].T+MB[:3,3]),axis=1)
        print('   RIGID', {k:rec[k] for k in('votes','rival','images_b','share','spread_m')},'err',round(float(np.median(e)),3),round(float(e.max()),3),flush=True)
    return M,rec
ra.align=al
for mode in (('rigid',) if os.environ.get('REUSE') else ('rigid','one by one')):
    ra.linked_images=old if mode=='rigid' else (lambda *x:set())
    (w/'init_align.json').unlink(missing_ok=True); T.clear(); t=time.time()
    try: sl.link([sl.SectionInput('A',dA,MA),sl.SectionInput('B',dB,P@MB)],w,os.environ.get('COLMAP','colmap'),sl.LinkOpts(ref='A',feature_gpu=False),log=lambda m:print('  ',m[:230],flush=True))
    except Stop: pass
    r=json.loads((w/'init_align.json').read_text())['B']; M=np.array(r['M']); e=np.linalg.norm(CB@M[:3,:3].T+M[:3,3]-(CB@MB[:3,:3].T+MB[:3,3]),axis=1)
    print(json.dumps(dict(a=a,b=b,mode=mode,weak=r.get('weak',False),used=r.get('used'),err_med=round(float(np.median(e)),3),err_max=round(float(e.max()),3),sec={k:round(v) for k,v in T.items()},align_sec=round(sum(v for k,v in T.items() if k in('point_triangulator','image_registrator'))),fit=r.get('fit'))),flush=True)
