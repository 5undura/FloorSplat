"""Errors against the reference, run from the work folder. args: floor, project folder, reg | merge | link.
reg: every section on its own best similarity. merge / link: a section attached to another by images is compared with that one (which is first laid on
the reference); with a floor plan the coordinates of plan and reference are the same, so nothing is laid on anything."""
import sys,json; from pathlib import Path; import numpy as np; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from scipy.spatial.transform import Rotation as Ro; from floorsplat.colmap import model as cm, auto_place as ap
F,P,what=sys.argv[1],Path(sys.argv[2]),sys.argv[3]; r=f'd/recordings/{F}_0/'
T=np.load(r+'gt_aligned_camera/trajectory_transforms.npy'); tt=np.load(r+'gt_aligned_camera/trajectory_timestamps.npy'); ft=np.load(r+'rgb/camera-rgb_frame_timestamps.npy')
def mdir(n):
    d=P/'sections'/n/'data_clean'; return (d if (d/'sparse/0').exists() else P/'sections'/n/'data')/'sparse/0'
def gt(n,names):
    v=np.array(json.load(open(P.parent/f'clips/{n}.json'))); k=v[[int(Path(x).stem.split('_')[-1]) for x in names]]
    G=T[np.abs(tt[None]-ft[k][:,None]).argmin(1)]; return G[:,:3,3],G[:,:3,:3]
def fit(C,R,p,Rg):
    """similarity C -> p, robust to a few misplaced cameras: rotation from the camera rotations, as in ../corridor"""
    k=np.ones(len(C),bool); Gi=Rg@np.transpose(R,(0,2,1))
    for _ in range(15):
        G=Ro.from_matrix(Gi[k]).mean().as_matrix(); rot=np.degrees(Ro.from_matrix(G.T@Gi).magnitude()); Q=C@G.T; q=Q[k]-Q[k].mean(0)
        s=(q*(p[k]-p[k].mean(0))).sum()/(q*q).sum(); t=(p[k]-s*Q[k]).mean(0); e=np.linalg.norm(s*Q+t-p,axis=1); n=(e<max(2.5*np.median(e),.1))&(rot<max(3*np.median(rot),2))
        if (n==k).all(): break
        k=n
    M=np.eye(4); M[:3,:3]=s*G; M[:3,3]=t; return M,e,rot
def size(M): return float(np.cbrt(np.linalg.det(M[:3,:3])))
def cams(I): return np.array([i.center for i in I]),np.array([i.R.T for i in I])
if __name__=='__main__':
    names=sorted(d.name for d in (P/'sections').iterdir()); S={}
    for n in names:
        if not (mdir(n)/'images.bin').exists(): print(json.dumps(dict(sec=n,registered=False))); continue
        m=cm.read_model(mdir(n)); I=sorted(m.images.values(),key=lambda i:i.name); C,R=cams(I); p,Rg=gt(n,[i.name for i in I]); S[n]=(m,C,R,p,Rg,*fit(C,R,p,Rg))
        if what=='reg':
            _,_,_,_,_,M,e,rot=S[n]; Fr,rec=ap.section_frame(m); K=[]
            for k in np.array_split(np.arange(len(C)),4):
                c,d=C[k]-C[k].mean(0),p[k]-p[k].mean(0); K.append(float(np.sqrt((d*d).sum()/(c*c).sum())/size(M)))
            up=float(np.degrees(np.arccos(np.clip((Fr[:3,:3]/size(Fr))[2]@(M[:3,:3]/size(M)).T@[0,0,1],-1,1))))
            print(json.dumps(dict(sec=n,images=f'{len(C)}/{len(list((P/"sections"/n/"frames").glob("*.jpg")))}',path_m=round(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())),err_med_m=round(float(np.median(e)),2),
              err_max_m=round(float(e.max()),2),rot_med=round(float(np.median(rot)),1),quarter=[round(min(K),2),round(max(K),2)],size=round(size(Fr)/size(M),2),tilt=round(up,1),scale_from=rec['scale_from'],unsure=rec.get('size_unsure'))),flush=True)
    if what=='reg': sys.exit()
    plan=(P/'floorplan/plan.json').exists(); L=json.load(open(P/'merged/layout.json')); L=L.get('sections',L); D={}
    if what=='merge': D={n:(np.array(L[n].get('matrix_4x4',L[n].get('matrix'))),None) for n in names if n in L}
    else:
        J=cm.read_model(next((P/'link').rglob('images.bin')).parent if len(sys.argv)<5 else sys.argv[4])
        for n in names:
            I=sorted((i for i in J.images.values() if i.name.startswith(n+'__')),key=lambda i:i.name)
            if I: D[n]=(None,(*cams(I),*gt(n,[i.name.split('__')[1] for i in I])))
    def placed(n):
        M,x=D[n]
        if x: return x
        _,C,R,p,Rg=S[n][:5]; return C@M[:3,:3].T+M[:3,3],M[:3,:3]/size(M)@R,p,Rg
    # how near a section's registered cameras come to another section's, and looking the same way (within 60 degrees), on the reference
    def near(a,b):
        pa,Ra,pb,Rb=S[a][3],S[a][4],S[b][3],S[b][4]; d=np.linalg.norm(pa[:,None]-pb[None],axis=2); d[(Ra[:,:,2]@Rb[:,:,2].T)<.5]=99; return round(float(d.min()),1)
    base=sys.argv[5] if len(sys.argv)>5 else None
    for n in names:
        if n not in D: print(n,'not in layout'); continue
        C,R,p,Rg=placed(n); src=L[n].get('source'); ref=base or L[n].get('ref'); A=np.eye(4)
        if not plan or base:
            if ref is None or ref==n: ref=None
            else: A=fit(*placed(ref))[0]
        s=size(A); e=np.linalg.norm(C@A[:3,:3].T+A[:3,3]-p,axis=1); own,_,_=fit(C,R,p,Rg); rot=np.degrees(Ro.from_matrix((own[:3,:3]/size(own)).T@A[:3,:3]/s).magnitude())
        exy=np.linalg.norm((C@A[:3,:3].T+A[:3,3]-p)[:,:2],axis=1)
        print(json.dumps(dict(sec=n,source=src,search=L[n].get('search'),ref=ref,err_m=None if not plan and ref is None else [round(float(x),2) for x in (e.min(),np.median(e),e.max())],err_xy=round(float(np.median(exy)),2),
          rot=round(float(rot),1),near={m:near(n,m) for m in names if m!=n and near(n,m)<5},size_vs_ref=round(s/size(own),3),size_abs=round(1/size(own),2))))
