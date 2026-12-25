"""align_pair from a given start, as by_layout does it: which starts do the images confirm, and where do they put the section?"""
import sys,json,pickle,os; from pathlib import Path; import numpy as np; import at_alternatives as p; from at_alternatives import FJ,T,K,size
from floorsplat.placement import rot_z; from floorsplat.colmap import seam_register as sr, auto_place as ap, model as cm
EX=os.environ['COLMAP']; a,b=sys.argv[1:3]
def src(n):
    d=Path(FJ,'w/p/sections',n) if n[0]=='v' else Path(FJ,{'BE':'BE_2_walk','E2':'E2_2_walk'}[n[:2]],'p/sections',n[3:]); d=d/'data_clean' if (d/'data_clean/sparse/0').exists() else d/'data'; return sr.Source(n,d/'sparse/0',d/'images')
sa,sb=src(a),src(b); U=np.eye(4)
if a[0]=='v': Q=ap.section_frame(cm.read_model(sa.model_dir))[0]; U[:3,:3]=Q[:3,:3]/size(Q)@np.linalg.inv(T[a][0][:3,:3]/size(T[a][0]))
Ma,Mb=U@T[a][0],U@T[b][0]; P=T[b][1]@Mb[:3,:3].T+Mb[:3,3]; c=P.mean(0); w=np.linalg.svd((P-c)[:,:2],full_matrices=False)[2][0]; along=np.r_[w,0]; side=np.r_[-w[1],w[0],0]
S={'near the truth':(0,.7,.4,.9),'moved 4 m':(0,4,0,1),'moved -4 m':(0,-4,0,1),'moved 8 m':(0,8,0,1),'moved -8 m':(0,-8,0,1),'turned 180':(180,0,0,1)}
near=sr.Opts(max_images=60,select='near',min_spread=ap.MIN_SPREAD_ENDS,max_change=ap.LAYOUT_MAX_CHANGE,min_images=4)
good=T[b][5]<1; C=T[b][1]
for k,(yaw,u,v,s) in S.items():
    if len(sys.argv)>3 and k not in sys.argv[3].split(','): continue
    G=np.eye(4); G[:3,:3]=s*rot_z(yaw)[:3,:3]; G[:3,3]=c-G[:3,:3]@c+u*along+v*side; W=Path('st')/f'{a}{b}{k}'.replace(' ','_')
    M=G@Mb; Z,r=sr.align_pair(EX,sa,sb,Ma,M,W.resolve(),near); e=None
    if Z is not None:
        X=Ma@Z; e=round(float(np.median(np.linalg.norm(C@X[:3,:3].T+X[:3,3]-P,axis=1)[good])),2)
        if (r.get('inliers') or 0)<sr.Opts().min_images and not ap._confirms(X,M,C): r['reason']='few images, somewhere else'; Z=None
    g=r.get('rigid') or {}
    print(json.dumps(dict(pair=f'{a} {b}',start=k,share=p.ev(a,Ma,b,M,2,30)[:2] if (a,b) in p.N else None,used=Z is not None,err_m=e,images=r.get('inliers'),reason=str(r.get('reason'))[:130],votes=g.get('votes'),agree=g.get('share'),rival=g.get('rival'),s=r.get('seconds'))),flush=True)
    import shutil; shutil.rmtree(W,ignore_errors=True)
