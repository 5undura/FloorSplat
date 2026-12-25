"""Does placement's better start change what link makes of it? link (common_focal on) from both starts: the vote of the sections as registered, and the
vote after the common focal length. args: folder of ../false_joins, a~b~t ... ; env FJ, OUT (votes.pkl of place_focal.py), COLMAP"""
import os,sys; sys.path.insert(0,sys.argv[1]); from ev import truth
import json,pickle,shutil,time; from pathlib import Path; import numpy as np
from floorsplat.colmap import sfm_link as sl; from shared import src,load
OUT=Path(os.environ['OUT']); size=lambda M:float(np.cbrt(np.linalg.det(M[:3,:3]))); L=pickle.load(open(OUT/'votes.pkl','rb'))
for key in sys.argv[2:]:
    a,b,t=key.split('~'); MA=np.array(json.load(open(f'sh/{a}/frame.json'))['M']); k=size(MA); CB=load(b)[3]; R={}
    for v in('was','same'):
        w=OUT/f'link~{key}~{v}'; f=w/'result.json'
        if not f.exists():
            shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); t0=time.time(); S0=L[key,v]['S']
            # link reads <data>/sparse/0 and <data>/images
            D=[]
            for n in(a,b): d=w/f'data_{n}'; (d/'sparse').mkdir(parents=True); s=src(n); (d/'sparse/0').symlink_to(Path(s.model_dir).resolve()); (d/'images').symlink_to(Path(s.image_dir).resolve()); D.append(d)
            rep=sl.link([sl.SectionInput('a',D[0],MA),sl.SectionInput('b',D[1],MA@S0)],w/'w',os.environ['COLMAP'],sl.LinkOpts(ref='a',feature_gpu=False),log=lambda m:print('  ',m[:200],flush=True))
            q=json.loads((w/'w/init_align.json').read_text())['b']; M=[np.linalg.inv(MA)@np.array(q['M']),np.linalg.inv(np.array(rep['sections']['a']['matrix_4x4']))@np.array(rep['sections']['b']['matrix_4x4'])]
            f.write_text(json.dumps(dict(S=[np.asarray(S0).tolist()]+[m.tolist() for m in M],shared=rep.get('shared_points'),sec=round(time.time()-t0)))); shutil.rmtree(w/'w')
        R[v]=json.loads(f.read_text())
    X=lambda M:CB@M[:3,:3].T+M[:3,3]
    for i,s in enumerate(('placement','link start','link end')):
        P,Q=np.array(R['was']['S'][i]),np.array(R['same']['S'][i]); e=k*np.linalg.norm(X(P)-X(Q),axis=1); T=[truth(dict(a=a,b=b,S=M)) for M in(P,Q)]
        print(key,s,'the two apart: size %+.2f%%, cameras %.3f/%.3f m'%(100*np.log(size(Q)/size(P)),np.median(e),e.max()),'against the reference: size',['%+.1f%%'%(100*np.log(x['size'])) for x in T],'m',[round(x['m'],3) for x in T],'shared',[r['shared'] for r in R.values()],flush=True)
