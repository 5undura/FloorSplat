"""Cut one SlugTrails walk into sections, one per corridor, and write <floor><arm>/p/project.yaml. Run from the work folder (d/ = files of the
dataset, same paths). args: floor [walk]. Env COLMAP, BRUSH. Then: floorsplat run --until register <floor><arm>/p.
walk: without the standing turns. The people recording stood still every 5 to 15 m and turned a full circle (labels/panorama_timestamp_labels.csv);
the seconds of each turn are left out, on until the camera looks within 15 degrees of where it looked before (at most 4 s more)."""
import json,os,subprocess,sys; import numpy as np,yaml
# seconds since the first pose. Chosen on the walked path alone, before anything was registered: a section ends where the walk comes back to a
# crossing and starts a new corridor (or turns into one). The seconds between two sections are dropped.
S={'BE_2':[('a',2,150),('b',156,234),('c',240,343),('d',350,438),('e',444,512),('f',518,666)],
'E2_2':[('a',2,124),('b',143,227),('c',233,362),('d',387,440),('e',461,583),('f',589,632),('g',638,734),('h',757,806)],
# held-out floors of ../false_joins, chosen the same way
'PS_2':[('a',80,178),('b',183,326),('c',332,440),('d',446,535),('e',541,605),('f',611,708)],
'BE_0':[('a',2,62),('b',66,178),('c',184,240),('d',246,282),('e',288,380)],
'E2_3':[('a',4,112),('b',118,205),('c',211,262),('d',268,385),('e',391,492),('f',498,612),('g',618,706)],
'BE_1':[('a',2,95),('b',100,160),('c',166,245),('d',250,352),('e',366,455),('f',460,522),('g',528,612),('h',618,700)]}
F=sys.argv[1]; W='walk' in sys.argv; O=F+'_walk'*W; r=f'd/recordings/{F}_0/'; T=np.load(r+'gt_aligned_camera/trajectory_transforms.npy')
t=np.load(r+'gt_aligned_camera/trajectory_timestamps.npy'); f=np.load(r+'rgb/camera-rgb_frame_timestamps.npy'); s=(f-t[0])/1e9
yaw=np.unwrap(np.arctan2(T[:,1,2],T[:,0,2]))[np.searchsorted(t,f).clip(0,len(t)-1)]; keep=np.ones(len(f),bool)
if W:
    for x in np.genfromtxt(r+'labels/panorama_timestamp_labels.csv',delimiter=',',skip_header=1):
        i,j=np.searchsorted(f,x[:2]); d=np.abs((yaw[j:j+120]-yaw[max(i-15,0)]+np.pi)%(2*np.pi)-np.pi)<np.radians(15); keep[i:j+(int(d.argmax()) if d.any() else 0)]=False
os.makedirs(O+'/clips',exist_ok=True); secs=[]; H=os.getcwd()
for n,a,b in S[F]:
    i,j=map(int,np.searchsorted(s,[a,b])); k=np.flatnonzero(keep[i:j]); o=f'{O}/clips/{n}.mp4'; json.dump([int(x)+i for x in k],open(f'{O}/clips/{n}.json','w'))   # video frame -> frame of the recording
    c=np.split(k,np.flatnonzero(np.diff(k)>1)+1); sel='+'.join(f'between(n,{x[0]},{x[-1]})' for x in c); print(O,n,f'{len(k)/30:.0f} of {(j-i)/30:.0f} s, {len(c)-1} turns inside left out',flush=True)
    # middle 1272 of 1408 px: inside the disk of valid pixels (radius 900 px, valid_mask.png), then 1000 px (focal length 479 px, 92 degrees)
    if not os.path.exists(o): subprocess.run(['ffmpeg','-v','error','-y','-threads',os.environ.get('OMP_NUM_THREADS','2'),'-ss',f'{max(i/30-.01,0):.3f}','-t',f'{(j-i)/30+.02:.3f}','-i',r+'rgb/camera-rgb_undistorted.mp4','-vf',f"select='{sel}',setpts=N/30/TB,crop=1272:1272:68:68,scale=1000:1000",'-r','30','-an','-c:v','libx264','-crf','14','-preset','veryfast','-threads',os.environ.get('OMP_NUM_THREADS','2'),o],check=True)
    secs.append({'name':n,'video':f'{H}/{o}'})
os.makedirs(O+'/p',exist_ok=True)
yaml.safe_dump({'tools':{'colmap':os.environ.get('COLMAP','colmap'),'brush':os.environ.get('BRUSH','brush')},'gpu_profile':'8gb','sections':secs},open(O+'/p/project.yaml','w'),sort_keys=False)
