"""The bridge clip's registration again with a given focal length and lens, held fixed (triangulate, bundle adjust, three times), so that the bridge
does not depend on the focal length it found itself. args: section folder, focal length, k1, k2. env COLMAP. Writes <section folder>/f<focal>/m"""
import os,sys,subprocess,shutil; from pathlib import Path; from floorsplat.colmap import model as cm, sfm_link as sl
s=Path(sys.argv[1]); f,k1,k2=map(float,sys.argv[2:5]); d=s/f'f{f:g}'; shutil.rmtree(d,ignore_errors=True); d.mkdir()
m=max((cm.read_model(q) for q in (s/'colmap/sparse').glob('[0-9]*')),key=lambda x:len(x.images)); n0=len(m.images)
for c in m.cameras.values(): c.params=type(c.params)(8) if 0 else c.params; c.params[:]=[f,f,c.width/2,c.height/2,k1,k2,0,0]
cm.write_model(cm.Model(m.cameras,{i.id:cm.Image(i.id,i.q,i.t,i.camera_id,i.name) for i in m.images.values()},{}),d/'0'); cur='0'
im=next(p for p in (s/'images',s/'frames/images',s/'frames') if p.is_dir())
def run(op,o,*x): (d/o).mkdir(); subprocess.run([os.environ['COLMAP'],op,*map(str,x),'--output_path',str(d/o)],check=True,stdout=open(d/'log','a'),stderr=subprocess.STDOUT)
for k in range(3):
    run('point_triangulator',f't{k}','--database_path',s/'colmap/db.db','--image_path',im,'--input_path',d/cur,'--clear_points','1',*sl.TRI_ARGS)
    o='m' if k==2 else f'b{k}'; run('bundle_adjuster',o,'--input_path',d/f't{k}','--BundleAdjustment.refine_focal_length','0','--BundleAdjustment.refine_principal_point','0','--BundleAdjustment.refine_extra_params','0'); cur=o
J=cm.read_model(d/'m'); print(s.name,f,'images',n0,'points',len(J.points),'px %.3f'%(sum(p.error for p in J.points.values())/len(J.points)))
