"""Cut the sections out of ADVIO videos 13 to 19 (z/<n>/advio-<n>/iphone) and write w/p/project.yaml. Then: floorsplat run --only extract,register.
Env COLMAP."""
import subprocess,numpy as np,yaml,os
S={13:[('a',5,25),('b',25,45),('c',64,78),('d',78,102),('e',102,126),('f',138,151)],
16:[('a',4,25),('b',25,45),('c',45,62),('d',108,133),('e',133,146)],
17:[('a',3,19),('b',19,37),('c',37,54),('d',54,80),('e',80,108)],
18:[('a',3,15),('b',90,112),('c',150,170),('d',170,196)],
19:[('a',3,22),('b',22,42),('c',62,90),('d',90,112),('e',124,141)]}
H=os.getcwd(); os.makedirs('w/clips',exist_ok=True); secs=[]
for v,L in S.items():
    f=np.loadtxt(f'z/{v}/advio-{v}/iphone/frames.csv',delimiter=',')
    for n,a,b in L:
        i,j=np.searchsorted(f[:,0],[a,b]); o=f'w/clips/v{v}{n}.mp4'
        open(o+'.txt','w').write(f'{v} {i} {j}')
        if not os.path.exists(o): subprocess.run(['ffmpeg','-v','error','-y','-threads','2','-i',f'z/{v}/advio-{v}/iphone/frames.mov','-vf',f"select='between(n,{i},{j-1})',setpts=N/60/TB",'-r','60','-an','-c:v','libx264','-crf','14','-preset','veryfast','-threads','2',o],check=True)
        secs.append({'name':f'v{v}{n}','video':f'{H}/{o}'})
os.makedirs('w/p',exist_ok=True)
yaml.safe_dump({'tools':{'colmap':os.environ.get('COLMAP','colmap')},'gpu_profile':'8gb','sections':secs,'extract':{'min_diff':4,'sharp_ratio':.8,'max_frames':110},'register':{'matcher':'sequential','mapper':'incremental'}},open('w/p/project.yaml','w'),sort_keys=False)
