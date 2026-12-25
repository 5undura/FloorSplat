"""SlugTrails sections (../slugtrails) placed on the plan by captured room alone: horizontal error against the reference, no COLMAP needed.
args: floor, project folder with registered sections. Run from the ../slugtrails work folder. Prints one JSON line per section."""
import sys,json; from pathlib import Path; import numpy as np; ROOT=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments/slugtrails')]
import inspect; from scipy.spatial.transform import Rotation as Ro; from floorsplat import placement as pl; from floorsplat.schemas import Plan,Room
import re; src=(ROOT/'experiments/slugtrails/plan.py').read_text(); B=eval(re.search(r"^B=(\{.*?\n?.*?\))\}\nF,p=",src,re.S|re.M).group(1)+'}'); F,P=sys.argv[1],Path(sys.argv[2]); sys.argv=[sys.argv[0],F,str(P),'x']
import score as sc; from floorsplat.colmap import model as cm
plan=Plan([Room(k,[(a,b),(c,b),(c,d),(a,d)]) for k,(a,b,c,d) in B[F][0].items()]); new='size_free' in inspect.signature(pl.room_hint_model).parameters
for d in sorted((P/'sections').iterdir()):
    n=d.name
    if not (sc.mdir(n)/'images.bin').exists(): continue
    m=cm.read_model(sc.mdir(n)); I=sorted(m.images.values(),key=lambda i:i.name); C,R=sc.cams(I); p,Rg=sc.gt(n,[i.name for i in I]); own,_,_=sc.fit(C,R,p,Rg)
    M,rec=pl.room_hint_model(m,plan,B[F][1][n],**({'size_free':True} if new else {})); e=np.linalg.norm((C@M[:3,:3].T+M[:3,3]-p)[:,:2],axis=1)
    rot=np.degrees(Ro.from_matrix((own[:3,:3]/sc.size(own)).T@M[:3,:3]/sc.size(M)).magnitude())
    print(json.dumps(dict(sec=n,rooms=B[F][1][n],err_xy=round(float(np.median(e)),2),turn=round(float(rot)),size=round(sc.size(M)/sc.size(own),2),unsure=bool(rec['ambiguous'] or rec.get('poor_fit')),other=rec.get('other'),fit=rec['fit'],scores=[c['score'] for c in rec['candidates']])),flush=True)
