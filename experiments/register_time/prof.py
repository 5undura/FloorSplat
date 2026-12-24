"""Run the whole register stage on one BundleFusion apt0 section with rough position priors and print its log (experiment).
FLAT_WORK: images sfm/img/<frame>.jpg (every 4th), P.npy (world-from-camera per frame), up.npz (up). COLMAP: the program.
python prof.py <project folder> <first frame> <last frame> [lines for register: in project.yaml]"""
import sys,os,json,time; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from floorsplat.project import Project; from floorsplat.stages.base import StageContext; from floorsplat.stages.register import Register
B=Path(os.environ['FLAT_WORK']); out,lo,hi=Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3])
F=out/'sections/s1/frames'
if not F.exists():
    F.mkdir(parents=True); k=np.arange(lo,hi,4); names=[f'f_{n+1:05d}_{i:06d}.jpg' for n,i in enumerate(k)]
    for n,i in zip(names,k): (F/n).symlink_to(B/f'sfm/img/{i:06d}.jpg')
    (F/'done.json').write_text(json.dumps({"version":1,"fps":10.0,"count":len(k)}))
    P=np.load(B/'P.npy'); up=np.load(B/'up.npz')['up']; rng=np.random.default_rng(0)
    x=np.cross(up,[1,0,.1]); x/=np.linalg.norm(x); Q=np.stack([x,np.cross(up,x),up]); g=np.arange(0,len(k)+40,40)
    E=np.stack([np.interp(np.arange(len(k)),g,rng.normal(0,.4,len(g))) for _ in range(2)],1); X=P[k,:3,3]@Q.T; X[:,:2]+=E
    (out/'sections/s1/colmap').mkdir(); (out/'sections/s1/colmap/priors.json').write_text(json.dumps({"version":1,"coordinate_system":"CARTESIAN","frames":[{"image":n,"xyz":p.tolist(),"sigma":[.5,.5,.3]} for n,p in zip(names,X)]}))
(out/'project.yaml').write_text(f"tools: {{colmap: {os.environ['COLMAP']}}}\nsections:\n  - {{name: s1, video: x.mp4}}\nregister:\n  extract_args: ['--FeatureExtraction.use_gpu','0']\n  match_args: ['--FeatureMatching.use_gpu','0']\n"+''.join('  '+a+'\n' for a in sys.argv[4:]))
p=Project(out); s,paths=p.sections()[0]; t=time.time()
r=Register().run(StageContext(p,s,paths,lambda m:print(f'[{time.time()-t:7.0f}]',m,flush=True))); print(r.ok,r.message)
