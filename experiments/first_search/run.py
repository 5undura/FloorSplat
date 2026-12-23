"""align_pair with images sampled from the ends or evenly. Env FLAT_WORK, COLMAP as in ../rigid_align (its sections 0, 1200, 1800,
3200, 3800 of 4400 frames and 0, 1000, 2600, 5000, 6800 of 1120). args: ends-60,even-60,... [mid,end,short,none]. Run one at a time."""
import sys,os,json,time,shutil; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src')); import numpy as np
from PIL import Image,ImageOps; from scipy.spatial.transform import Rotation as Ro
from floorsplat.colmap import seam_register as sr, model as cm, rigid_align as ra
H=Path(os.environ['FLAT_WORK']); W=H/'first_search'; W.mkdir(exist_ok=True)
G={i.name:i.center for i in cm.read_model(H/'und/sparse').images.values()}
# name, A model start, A frames, B model start, B frames, mirrored
T=[('mid','1200/0',1200,None,0,None,0),('mid','0/5000',0,None,5000,None,0),('mid','3200/1000',3200,None,1000,None,0),('mid','3800/2600',3800,None,2600,None,0),
('mid','3800/0',3800,None,0,None,0),('mid','1200/6800',1200,None,6800,None,0),('mid','3800/1000',3800,None,1000,None,0),
('end','1800-4440/480-1120',1800,(1800,4440),0,(480,1120),0),('end','0-2600/5680-6120',0,(0,2600),5000,(5680,6120),0),('end','1200-4200/6800',1200,(1200,4200),6800,None,0),
('short','1800-4160/480-1120',1800,(1800,4160),0,(480,1120),0),('short','0-2120/5680-6120',0,(0,2120),5000,(5680,6120),0),('none','1200/0 mirrored',1200,None,0,None,1),('none','3800/2600 mirrored',3800,None,2600,None,1),('none','3200/1000 mirrored',3200,None,1000,None,1),
('none','0/5000 mirrored',0,None,5000,None,1),('none','unrelated',0,(3100,4400),5000,None,0)]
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
done={(r['name'],r['cfg']) for r in map(json.loads,open(W/'res.jsonl'))} if (W/'res.jsonl').exists() else set()
for cfg in sys.argv[1].split(','):
    for kind,name,a,ca,b,cb,mir in T:
        if (name,cfg) in done or (len(sys.argv)>2 and kind not in sys.argv[2].split(',')): continue
        r=W/'w'; shutil.rmtree(r,ignore_errors=True); r.mkdir(); sa,MA,CA=load(a,4400,ca,r,0); sb,MB,CB=load(b,1120,cb,r,mir)
        s0=np.cbrt(np.linalg.det(MB[:3,:3]))*1.2; sel,n=cfg.split('-'); t=time.time()
        S,rec=sr.align_pair(os.environ.get('COLMAP','colmap'),sa,sb,MA,np.diag([s0]*3+[1.]),r/'w',sr.Opts(max_images=int(n),select=sel,min_spread=.25),
          extract_args=['--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads','2'],match_args=['--FeatureMatching.use_gpu','0','--FeatureMatching.num_threads','2'])
        g=rec.get('rigid') or {}; o=dict(kind=kind,name=name,cfg=cfg,sec=round(time.time()-t),ok=S is not None,method=rec.get('method','old'),votes=g.get('votes'),share=g.get('share'),rigid_reason=g.get('reason'),reason=(rec.get('reason') or '')[:150])
        if S is not None and not mir:
            e=np.linalg.norm((CB@S[:3,:3].T+S[:3,3])@MA[:3,:3].T+MA[:3,3]-(CB@MB[:3,:3].T+MB[:3,3]),axis=1)*100; o['err']=[round(float(np.median(e)),1),round(float(e.max()),1)]
        print(json.dumps(o),flush=True); open(W/'res.jsonl','a').write(json.dumps(o)+'\n')
