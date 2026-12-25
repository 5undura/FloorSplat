"""Link two sections and compare the size of the second one with the bridge clip after each step. The start is the bridge's own answer.
args: name, model folder's data A, data B, clip A, clip B, bridge model, bridge clip, frame.json of A, model that frame.json belongs to. env COLMAP, COMMON (1: common_focal on)"""
import sys,os,json,shutil; from pathlib import Path; import numpy as np
from floorsplat.colmap import sfm_link as sl; from ref import sim; from sfm4 import cams
nm,da,db,ca,cb,br,cbr,fr,m0=sys.argv[1:10]; size=lambda M:float(np.cbrt(np.linalg.det(np.array(M)[:3,:3])))
def mat(q): M=np.eye(4); M[:3,:3]=q[0]*q[1]; M[:3,3]=q[2]; return M
def onto(X,Y):                                   # path X onto path Y at the times both have
    (C,t),(D,u)=X,Y; k=(t>=u[0])&(t<=u[-1]); return mat(sim(C[k],np.stack([np.interp(t[k],u,D[:,j]) for j in range(3)],1)))
A,B,R=cams(da+'/sparse/0',ca),cams(db+'/sparse/0',cb),cams(br,cbr); G=np.linalg.inv(onto(A,R))@onto(B,R); MA=np.array(json.load(open(fr))['M'])@onto(A,cams(m0,ca)); MB=MA@G
w=Path('link')/nm; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True)
rep=sl.link([sl.SectionInput('a',Path(da).resolve(),MA),sl.SectionInput('b',Path(db).resolve(),MB)],w.resolve(),os.environ['COLMAP'],sl.LinkOpts(ref='a',feature_gpu=False,common_focal=os.environ['COMMON']=='1'),log=lambda m:print('  ',m[:260],flush=True))
S=[np.linalg.inv(MA)@np.array(json.loads((w/'init_align.json').read_text())['b']['M']),np.linalg.inv(np.array(rep['sections']['a']['matrix_4x4']))@np.array(rep['sections']['b']['matrix_4x4'])]
X=B[0]@G[:3,:3].T+G[:3,3]; k=size(MA)
for n,s in zip(('link start','link after BA'),S): e=k*np.linalg.norm(B[0]@s[:3,:3].T+s[:3,3]-X,axis=1); print(nm,n,'size against the bridge %+.1f%%'%(100*np.log(size(s)/size(G))),'distance m %.2f/%.2f'%(np.median(e),e.max()),'shared points',rep.get('shared_points'),flush=True)
