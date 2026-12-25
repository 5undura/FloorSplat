"""The same two sections with one common focal length: each is triangulated and bundle adjusted again with the focal length held at f (its own, or
one value for both), then voted together. args: folder of ../false_joins, a~b, f... (0 = each its own; the ratio of the two axes is kept). env FJ, COLMAP, OUT"""
import os,sys; sys.path.insert(0,sys.argv[1]); os.environ.pop('RF',None); from ba_size import *; from shared import judge,load
from sfm4 import cams as clipcams; from four import track
def reba(n,f,w):
    d=w/f'{n}_{f:g}'
    if (d/'m/images.bin').exists(): return cm.read_model(d/'m')
    shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); m=cm.read_model(f'sh/{n}/tri_d'); subdb(d/'db.db',list(m.images)); (d/'img').mkdir()
    for i in m.images.values(): os.link(H/f'sh/{n}/img/{i.name}',d/'img'/i.name)
    for c in m.cameras.values():
        if f: k=f/np.sqrt(c.params[0]*c.params[1]); c.params[:2]*=k
    cm.write_model(cm.Model(m.cameras,{i.id:cm.Image(i.id,i.q,i.t,i.camera_id,i.name) for i in m.images.values()},{}),d/'0'); cur='0'
    run=lambda op,o,*x:((d/o).mkdir(),subprocess.run([EX,op,*map(str,x),'--output_path',str(d/o)],check=True,stdout=open(d/'log','a'),stderr=subprocess.STDOUT))
    for k in range(3):
        run('point_triangulator',f't{k}','--database_path',d/'db.db','--image_path',d/'img','--input_path',d/cur,'--clear_points','1',*sl.TRI_ARGS)
        o='m' if k==2 else f'b{k}'; run('bundle_adjuster',o,'--input_path',d/f't{k}','--BundleAdjustment.refine_focal_length','0','--BundleAdjustment.refine_principal_point','0','--BundleAdjustment.refine_extra_params','0'); cur=o
    return cm.read_model(d/'m')
def err(m): e=[p.error for p in m.points.values() if p.error<1e6]; return float(np.mean(e)),len(m.points)
if __name__=='__main__':
    a,b=sys.argv[2].split('~'); OUT.mkdir(exist_ok=True)
    for f in map(float,sys.argv[3:]):
        A,B=reba(a,f,OUT),reba(b,f,OUT); d=ra.correspondences(OUT/f'{a}~{b}.db',A,B) if (OUT/f'{a}~{b}.db').exists() else None
        if d is None: subdb(OUT/f'{a}~{b}.db',[*A.images,*B.images]); d=ra.correspondences(OUT/f'{a}~{b}.db',A,B)
        CB=np.array([i.center for i in B.images.values()]); ref=pickle.load(open('truth.pkl','rb'))
        S,rec=ra.align(d,CB,float(json.load(open(f'sh/{a}/frame.json'))['rec']['scale'])); s=size(S); r={}
        for n,m in((a,A),(b,B)):              # reference positions of the images: truth.pkl is in the units of the first registration
            m0=cm.read_model(f'sh/{n}/tri_d'); I=[i for i in m.images if i in m0.images]; C0=np.array([m0.images[i].center for i in I]); k=[np.linalg.norm(ref[n][1]-q,axis=1).argmin() for q in C0]; r[n]=(np.array([m.images[i].center for i in I]),ref[n][3][k])
        qa,qb=sim(*r[a]),sim(*r[b]); o=[np.linalg.norm(q[0]*r[n][0]@q[1].T+q[2]-r[n][1],axis=1) for n,q in((a,qa),(b,qb))]; X=r[b][0]@S[:3,:3].T+S[:3,3]; e=np.linalg.norm(qa[0]*X@qa[1].T+qa[2]-r[b][1],axis=1)
        print(a,b,'f',f or 'own',[next(iter(m.cameras.values())).params[:2].round(1).tolist() for m in(A,B)],'px',[round(err(m)[0],3) for m in(A,B)],'own error m',[round(float(np.median(x)),3) for x in o],'votes',rec['votes'],'share',rec['share'],'err',rec['err'],'size error %+.4f'%np.log(s*qa[0]/qb[0]),'joined error %.3f/%.3f'%(np.median(e),e.max()),'A per B %.4f'%s,flush=True)
        if a[:3]==b[:3]=='v13':
            L=[]
            for n,m in((a,A),(b,B)):
                I=sorted(m.images.values(),key=lambda x:x.name); v,i,_=map(int,open(H/f'w/clips/{n}.mp4.txt').read().split()); fr=np.loadtxt(H/f'z/{v}/advio-{v}/iphone/frames.csv',delimiter=',')[:,0]; L.append((np.array([x.center for x in I]),fr[[i+int(Path(x.name).stem.split('_')[-1]) for x in I]]))
            print('   A per B by trackers',*['%s %.4f'%(k,sim(L[1][0],track(k,L[1][1]))[0]/sim(L[0][0],track(k,L[0][1]))[0]) for k in('ARKit','ADVIO','Tango')],flush=True)
