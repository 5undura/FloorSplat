"""Stands in for Brush 0.3.0: splats = init.ply if there is one, else the COLMAP points."""
import sys
from pathlib import Path
import numpy as np
from floorsplat.trainers.brush import Brush
from floorsplat import plyio
a=sys.argv[1:]
if "--help" in a or not a:
    b=Brush(); print("brush 0.3.0\n"+"\n".join(b.required_options+b.finetune_options)); sys.exit()
d=Path(a[0]); arg=lambda k:a[a.index(k)+1]
out=Path(arg("--export-path")); out.mkdir(parents=True,exist_ok=True); n=arg("--total-steps")
ini=[p for p in d.rglob("init.ply")] or list(d.rglob("*.ply"))
if ini: g=plyio.read(ini[0])
else:
    from floorsplat.colmap import model as cm
    m=cm.read_model(next(d.rglob("images.bin")).parent); P=list(m.points.values())
    names=["x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity","scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    g=plyio.make(len(P),names)
    X=np.array([p.xyz for p in P],float); C=np.array([p.rgb for p in P],float)/255
    from scipy.spatial import cKDTree
    s=np.log(np.clip(cKDTree(X).query(X,k=4)[0][:,1:].mean(1),1e-4,.1))
    for i,k in enumerate("xyz"): g.data[k]=X[:,i]
    for i in range(3): g.data[f"f_dc_{i}"]=(C[:,i]-.5)/.28209; g.data[f"scale_{i}"]=s
    g.data["opacity"]=3; g.data["rot_0"]=1
plyio.write(out/f"export_{n}.ply",g)
print("args",a[1:])
