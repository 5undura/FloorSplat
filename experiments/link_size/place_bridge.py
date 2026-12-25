"""Size of placement's votes, and of link from them, against the bridge clip. args: a~b, bridge model, bridge clip. Run in the scratch folder of this
experiment (z, w, fw as for link_bridge.py); env FJ, OUT"""
import sys,os,json,pickle; from pathlib import Path; import numpy as np; from ref import sim; from sfm4 import cams
p,br,cbr=sys.argv[1:4]; a,b=p.split('~'); OUT=Path(os.environ['OUT']); FJ=Path(os.environ['FJ']); size=lambda M:float(np.cbrt(np.linalg.det(np.array(M)[:3,:3]))); L=pickle.load(open(OUT/'votes.pkl','rb')); R=cams(br,cbr)
def onto(X,Y):
    (C,t),(D,u)=X,Y; k=(t>=u[0])&(t<=u[-1]); q=sim(C[k],np.stack([np.interp(t[k],u,D[:,j]) for j in range(3)],1)); M=np.eye(4); M[:3,:3]=q[0]*q[1]; M[:3,3]=q[2]; return M
def rel(v,t):
    d=lambda n:FJ/f'sh/{n}/tri_{t}' if v=='was' else OUT/f'{n}~{t}~{v}/m'
    A,B=(cams(d(n),f'fw/clips/{n}.mp4.txt') for n in(a,b)); return np.linalg.inv(onto(A,R))@onto(B,R)
for t in 'fd':
    for v in('was','own','same'): print(p,t,v,'vote against the bridge %+.1f%%'%(100*np.log(size(L[f'{p}~{t}',v]['S'])/size(rel(v,t)))))
for v in('was','same'):
    f=OUT/f'link~{p}~f~{v}/result.json'
    if f.exists(): print(p,'link from',v,['%s %+.1f%%'%(n,100*np.log(size(s)/size(rel('was','d')))) for n,s in zip(('start given','start found','end'),json.loads(f.read_text())['S'])])
