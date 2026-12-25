import subprocess,numpy as np,yaml,os,sys
# name: video, first, last (13: seconds; 17, 19: frame numbers), most images
S={'mid':(13,90,114,110),'all':(13,78,126,220),'m19':(19,733,1903,110),'m17':(17,1662,2712,110)}; H=os.getcwd()
for n,(v,a,b,m) in S.items():
    if len(sys.argv)>1 and n not in sys.argv[1:]: continue
    f=np.loadtxt(f'z/{v}/advio-{v}/iphone/frames.csv',delimiter=','); i,j=np.searchsorted(f[:,0],[a,b]) if v==13 else (a,b); o=f'w/clips/{n}.mp4'; open(o+'.txt','w').write(f'{v} {i} {j}')
    if not os.path.exists(o): subprocess.run(['ffmpeg','-v','error','-y','-threads','1','-i',f'z/{v}/advio-{v}/iphone/frames.mov','-vf',f"select='between(n,{i},{j-1})',setpts=N/60/TB",'-r','60','-an','-c:v','libx264','-crf','14','-preset','veryfast','-threads','1',o],check=True)
    os.makedirs(f'w/{n}',exist_ok=True)
    yaml.safe_dump({'tools':{'colmap':os.environ['COLMAP']},'gpu_profile':'8gb','sections':[{'name':n,'video':f'{H}/{o}'}],'extract':{'min_diff':4,'sharp_ratio':.8,'max_frames':m},'register':{'matcher':'sequential','mapper':'incremental'}},open(f'w/{n}/project.yaml','w'),sort_keys=False)
