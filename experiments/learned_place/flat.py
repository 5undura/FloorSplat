"""ALIKED + LightGlue in place of SIFT on the pairs of ../first_search. Env FLAT_WORK, COLMAP as in ../rigid_align (its sections 0, 1200, 1800,
3200, 3800 of 4400 frames and 0, 1000, 2600, 5000, 6800 of 1120). args: <config> <pair number, ...|all>. Configs: sift, n16-lg, n16-bf, n160.02-lg0.5 (feature and match score) ...."""
import sys,os,json,pickle,time,shutil; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src')); import numpy as np
from PIL import Image,ImageOps; from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import seam_register as sr, model as cm, rigid_align as ra
H=Path(os.environ['FLAT_WORK']); W=H/'learned'; W.mkdir(exist_ok=True)
G={i.name:i.center for i in cm.read_model(H/'und/sparse').images.values()}
# name, A model start, A frames, B model start, B frames, mirrored
T=[('mid','1200/0',1200,None,0,None,0),('mid','0/5000',0,None,5000,None,0),('mid','3200/1000',3200,None,1000,None,0),('mid','3800/2600',3800,None,2600,None,0),
('mid','3800/0',3800,None,0,None,0),('mid','1200/6800',1200,None,6800,None,0),('mid','3800/1000',3800,None,1000,None,0),
('end','1800-4440/480-1120',1800,(1800,4440),0,(480,1120),0),('end','0-2600/5680-6120',0,(0,2600),5000,(5680,6120),0),('end','1200-4200/6800',1200,(1200,4200),6800,None,0),
('short','1800-4160/480-1120',1800,(1800,4160),0,(480,1120),0),('short','0-2120/5680-6120',0,(0,2120),5000,(5680,6120),0),('none','1200/0 mirrored',1200,None,0,None,1),('none','3800/2600 mirrored',3800,None,2600,None,1),('none','3200/1000 mirrored',3200,None,1000,None,1),
('none','0/5000 mirrored',0,None,5000,None,1),('none','unrelated',0,(3100,4400),5000,None,0)]
def feats(c):
    """n16 | n32 [lowest feature score] - lg | bf [lowest match score]"""
    x,y=c.split('-'); t={'n16':'ALIKED_N16ROT','n32':'ALIKED_N32'}[x[:3]]; m={'lg':('LIGHTGLUE','lightglue_min_score','0.1'),'bf':('BRUTEFORCE','brute_force_min_cossim','0.85')}[y[:2]]
    return ['--FeatureExtraction.type',t,'--AlikedExtraction.min_score',x[3:] or '0.2'],['--FeatureMatching.type','ALIKED_'+m[0],'--AlikedMatching.'+m[1],y[2:] or m[2]]
def load(lo,n,cut,out,mir):
    d=H/'ind'/f'{lo}_{lo+n}'/'und'; m=cm.read_model(d/'sparse'); I={k:i for k,i in m.images.items() if not cut or cut[0]<=int(i.name[:6])<cut[1]}
    C=np.array([i.center for i in I.values()]); s,R,t=ra.umeyama(C,np.array([G[i.name] for i in I.values()])); M=np.eye(4); M[:3,:3]=s*R; M[:3,3]=t; img=d/'images'
    if mir:
        F=np.diag([-1.,1,1]); img=out/'mi'; img.mkdir()
        for i in I.values():
            ImageOps.mirror(Image.open(d/'images'/i.name)).save(img/i.name,quality=95); i.q=Ro.from_matrix(F@i.R@F).as_quat()[[3,0,1,2]]; i.t=F@i.t
        for c in m.cameras.values(): c.params[2]=c.width-c.params[2]
    if mir or cut: (out/f'm{lo}').mkdir(); cm.write_model(cm.Model(m.cameras,I,{}),out/f'm{lo}'); sp=out/f'm{lo}'
    else: sp=d/'sparse'
    return sr.Source(str(lo),sp,img),M,C
_al=ra.align; tag=['']
def al(d,CB,m=1.,**k):
    S,rec=_al(d,CB,m,**k); pickle.dump(dict(d=d,CB=CB,m=m,S=S,rec=rec,tag=tag[0]),open(W/'d'/(tag[0]+'.pkl'),'wb')); return S,rec
ra.align=al; (W/'d').mkdir(exist_ok=True)
cfg=sys.argv[1]; ea,ma=([],[]) if cfg=='sift' else feats(cfg); res=W/'res.jsonl'
done={(r['name'],r['cfg']) for r in map(json.loads,open(res))} if res.exists() else set()
for k,(kind,name,a,ca,b,cb,mir) in enumerate(T):
    if (name,cfg) in done or (sys.argv[2]!='all' and str(k) not in sys.argv[2].split(',')): continue
    r=W/('w'+cfg); shutil.rmtree(r,ignore_errors=True); r.mkdir(); sa,MA,CA=load(a,4400,ca,r,0); sb,MB,CB=load(b,1120,cb,r,mir)
    s0=np.cbrt(np.linalg.det(MB[:3,:3]))*1.2; t=time.time(); tag[0]=f'{k}_{cfg}'
    S,rec=sr.align_pair(os.environ.get('COLMAP','colmap'),sa,sb,MA,np.diag([s0]*3+[1.]),r/'w',sr.Opts(max_images=int(os.environ.get('N','60')),select='even',min_spread=.25),extract_args=ea,match_args=ma)
    g=rec.get('rigid') or {}; o=dict(k=k,kind=kind,name=name,cfg=cfg,sec=round(time.time()-t),ok=S is not None,method=rec.get('method','old'),points_a=rec.get('points_a'),**{x:g.get(x) for x in('votes','share','rival','images_b','reason')},why=(rec.get('reason') or '')[:150])
    if S is not None and not mir:
        e=np.linalg.norm((CB@S[:3,:3].T+S[:3,3])@MA[:3,:3].T+MA[:3,3]-(CB@MB[:3,:3].T+MB[:3,3]),axis=1)*100; o['err']=[round(float(np.median(e)),1),round(float(e.max()),1)]
    print(json.dumps(o),flush=True); open(res,'a').write(json.dumps(o)+'\n')
