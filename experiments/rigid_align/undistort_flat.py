"""Undistort the registered flat and scale it to metres with the sensor poses (P.npy). arg: COLMAP model folder"""
import os, sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]/'src'))
import numpy as np, subprocess, shutil
from pathlib import Path
from floorsplat.colmap import model as cm, seam_register as sr
H=Path(os.environ['FLAT_WORK']); src=Path(sys.argv[1])
shutil.rmtree(H/'und',ignore_errors=True)
subprocess.run([os.environ.get('COLMAP','colmap'),'image_undistorter','--image_path',str(H/'sfm/img'),'--input_path',str(src),'--output_path',str(H/'und')],check=True,capture_output=True)
m=cm.read_model(H/'und/sparse'); G=np.load(H/'P.npy'); ims=sorted(m.images.values(),key=lambda i:i.name); ids=[int(i.name[:6]) for i in ims]
C=np.array([i.center for i in ims]); T=G[ids,:3,3]
a,b=C-C.mean(0),T-T.mean(0); keep=np.ones(len(C),bool)
for _ in range(5):
    a,b=C-C[keep].mean(0),T-T[keep].mean(0); U,D,Vt=np.linalg.svd(b[keep].T@a[keep]); S=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@S@Vt
    s=(D*np.diag(S)).sum()/(a[keep]**2).sum(); e=np.linalg.norm(s*a@R.T-b,axis=1); keep=e<max(.1,2.5*np.median(e))
print('images',len(ims),'scale',s,'vs sensor poses: median',np.median(e).round(3),'p90',np.quantile(e,.9).round(3),'max',e.max().round(2),'cam',next(iter(m.cameras.values())))
for im in m.images.values(): im.t=im.t*s
cm.write_model(cm.Model(m.cameras,m.images,{}),H/'und/sparse')
