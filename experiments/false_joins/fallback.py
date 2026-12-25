"""The whole align_pair on one pair with a given share limit: what does the older way (one image at a time) do once the vote is refused?
args: section A, section B, images, least share. Env as shared.py."""
import json,sys,time; import numpy as np; from pathlib import Path; from shared import src,frame,O,EX,sr; from floorsplat.colmap import auto_place as ap; from ev import truth
a,b,k,sh=sys.argv[1:5]; k=int(k); t=time.time(); MA,MB=frame(a)[0],frame(b)[0]
S,r=sr.align_pair(EX,src(a),src(b),MA,MB,O/'full'/f'{a}~{b}~{k}~{sh}',sr.Opts(max_images=k,min_images=ap.DENSE_MIN_IMAGES if k>60 else 6,select='even',min_spread=ap.MIN_SPREAD_ENDS,min_share=float(sh)),b_scale_guess=True)
g=r.get('rigid') or {}; e=truth(dict(a=a,b=b,S=S)) if S is not None else None
print(json.dumps(dict(a=a,b=b,images=k,min_share=float(sh),joined=S is not None,method=r.get('method'),votes=g.get('votes'),share=g.get('share'),vote_says=g.get('reason'),registered=r.get('registered_rounds'),reason=r.get('reason'),inliers=r.get('inliers'),off_m=e and round(e['m'],1),sec=round(time.time()-t))))
