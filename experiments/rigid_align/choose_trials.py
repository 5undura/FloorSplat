"""Which stretches of the video see the same place (sensor depth + poses), and the trials that follow from a fixed rule."""
import numpy as np
from PIL import Image
import os; from pathlib import Path; W=Path(os.environ['FLAT_WORK'])
P=np.array([np.loadtxt(f) for f in sorted((W/'x/apt0').glob('*.pose.txt'))]); np.save(W/'P.npy',P); ids=np.arange(0,8560,40); f,cx,cy=583,320,240
u,v=np.meshgrid(np.arange(8,640,16),np.arange(8,480,16)); D=[]
for i in ids: D.append(np.asarray(Image.open(W/f'x/apt0/frame-{i:06d}.depth.png'),float)/1000)
D=np.array(D); n=len(ids); V=np.zeros((n,n),np.float32)
inv=np.linalg.inv(P[ids])
for a in range(n):
    d=D[a][v,u]; ok=d>.2; X=np.c_[(u[ok]-cx)/f*d[ok],(v[ok]-cy)/f*d[ok],d[ok]]; X=X@P[ids[a],:3,:3].T+P[ids[a],:3,3]
    tot=max(ok.sum(),1)
    for b in range(n):
        Y=X@inv[b,:3,:3].T+inv[b,:3,3]; z=Y[:,2]; g=z>.2
        x=np.round(Y[g,0]/z[g]*f+cx).astype(int); y=np.round(Y[g,1]/z[g]*f+cy).astype(int)
        k=(x>=0)&(x<640)&(y>=0)&(y<480); dd=D[b][y[k],x[k]]
        V[a,b]=(np.abs(dd-z[g][k])<.1).sum()/tot
V=np.minimum(V,V.T); np.save(W/'V.npy',V)
# trials: A = 4400 frames, B = 1120 frames filmed at another time, both see the same place only in the middle 70% of A
O=V>.3           # frames 40 apart; pair sees the same >30%
LA,LB=110,28                         # A 4400 raw frames (every 4th = 1100 images), B 1120 raw frames
out=[]
n=len(V)
for a in range(0,n-LA+1,5):
    for b in list(range(0,max(0,a-LB)+1,5))+list(range(a+LA,n-LB+1,5)):
        S=O[a:a+LA,b:b+LB]; rows=S.any(1)
        e=int(.15*LA); ends=rows[:e].sum()+rows[-e:].sum(); mid=rows[e:-e].sum()
        out.append((a*40,b*40,int(rows.sum()),int(ends),int(mid),int(S.any(0).sum()),int(S.sum())))
out=np.array(out); 
best={}
for r in sorted(out[out[:,3]==0].tolist(),key=lambda r:(r[2],r[0])): best.setdefault(r[1],r)
print('first frame of A, of B, frames of A seeing B (of 110)')
for b,r in sorted(best.items()): print(r[0],r[1],r[2])
