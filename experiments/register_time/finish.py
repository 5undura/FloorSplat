"""register's external finish (triangulate -> BA with free lens -> triangulate, 2 rounds) from drifting poses, BA stop limits compared. 
FLAT_WORK, COLMAP as in prof.py. python finish.py <project folder of prof.py> <limit,limit,..> <seed>"""
import sys,os,shutil,subprocess,resource,copy; from pathlib import Path; import numpy as np; from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src')); from floorsplat.colmap import model as cm
run,tols,seed=sys.argv[1],sys.argv[2].split(','),int(sys.argv[3]); C=Path(run)/'sections/s1/colmap'; F=C.parent/'frames'; P=np.load(Path(os.environ['FLAT_WORK'])/'P.npy')
m=cm.read_model(C/'sparse_refined/0'); ims=sorted(m.images.values(),key=lambda i:i.name); n=len(ims); rng=np.random.default_rng(seed); g=np.arange(0,n+60,60)
dp=np.stack([np.interp(np.arange(n),g,rng.normal(0,.15,len(g))) for _ in range(3)],1); dr=np.stack([np.interp(np.arange(n),g,rng.normal(0,1.5,len(g))) for _ in range(3)],1)
c=next(iter(m.cameras.values())); c.params[:2]=np.array(c.params[:2])*1.03; c.params[4:]=0
for i,im in enumerate(ims):
    T=P[int(im.name.split('_')[-1][:6])]; R=(T[:3,:3]@Ro.from_euler('xyz',dr[i],degrees=True).as_matrix()).T; q=Ro.from_matrix(R).as_quat(); im.q=q[[3,0,1,2]]; im.t=-R@(T[:3,3]+dp[i]); im.xys=np.zeros((0,2)); im.pid=np.zeros(0,int)
W=Path(run+'_finish'); W.mkdir(exist_ok=True)
def colmap(*a):
    b=resource.getrusage(resource.RUSAGE_CHILDREN); r=subprocess.run([os.environ['COLMAP'],*map(str,a)],capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'2'}); e=resource.getrusage(resource.RUSAGE_CHILDREN)
    assert r.returncode==0,(r.stdout+r.stderr)[-1500:]; return e.ru_utime+e.ru_stime-b.ru_utime-b.ru_stime
def new(d): shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); return d
def tri(a,b): return colmap('point_triangulator','--database_path',C/'db_verified.db','--image_path',F,'--input_path',a,'--output_path',new(b))
def score(d):
    I=sorted(cm.read_model(d).images.values(),key=lambda i:i.name); X=np.array([i.center for i in I]); T=np.array([P[int(i.name.split('_')[-1][:6])][:3,3] for i in I])
    from floorsplat.colmap.rigid_align import umeyama; s,R,t=umeyama(X,T); e=100*np.linalg.norm(s*X@R.T+t-T,axis=1); q=[umeyama(X[k],T[k])[0]/s for k in np.array_split(np.arange(len(I)),4)]
    return f'{len(I)} images median {np.median(e):.2f} p95 {np.quantile(e,.95):.2f} max {e.max():.1f} cm, quarter {min(q):.3f}-{max(q):.3f}'
new(W/'init'); cm.write_model(cm.Model(m.cameras,m.images,{}),W/'init'); tri(W/'init',W/'t0'); print(run,'seed',seed,'start',score(W/'t0'),flush=True)
for tol in tols:
    cur=W/'t0'; ts=[]
    for k in range(2):
        ts.append(colmap('bundle_adjuster','--input_path',cur,'--output_path',new(W/'b'),'--BundleAdjustmentCeres.max_num_iterations','100',*([] if tol=='0' else ['--BundleAdjustmentCeres.function_tolerance',tol]))); tri(W/'b',W/f't{k+1}'); cur=W/f't{k+1}'; print('  tol',tol,'round',k+1,f'BA CPU {ts[-1]:.0f} s',score(cur),flush=True)
