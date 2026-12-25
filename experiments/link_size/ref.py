"""How well do the two ADVIO references agree with each other in size? window sizes and per section, and inside sections."""
import numpy as np,sys; from pathlib import Path
Z='z/%s/advio-%s/'
def sim(X,Y):
    mx,my=X.mean(0),Y.mean(0);U,D,V=np.linalg.svd((Y-my).T@(X-mx));S=np.diag([1,1,np.sign(np.linalg.det(U@V))]);R=U@S@V
    s=(D*np.diag(S)).sum()/((X-mx)**2).sum();return s,R,my-s*R@mx
def at(v,src,t):
    g=np.loadtxt(Z%(v,v)+src,delimiter=','); return np.stack([np.interp(t,g[:,0],g[:,k]) for k in(1,2,3)],1)
if __name__=='__main__':
    for v in ('13','16','17','18','19'):
        g=np.loadtxt(Z%(v,v)+'iphone/arkit.csv',delimiter=','); T0,T1=g[0,0],g[-1,0]; r=[]
        for a in np.arange(max(T0,0),T1-20,10):
            t=np.arange(a,a+20,.1); A,G=at(v,'iphone/arkit.csv',t),at(v,'ground-truth/pose.csv',t); s,R,o=sim(A,G); e=np.linalg.norm(s*A@R.T+o-G,axis=1); L=np.linalg.norm(np.ptp(A,0)); r.append((int(a),round(s,3),round(float(np.median(e)),2),round(float(L),1)))
        q=np.array([x[1] for x in r if x[3]>5]); print(v,'windows of 20 s: ADVIO/ARKit size, median misfit, extent',r); print('   spread of the size ratio: min %.3f median %.3f max %.3f sd %.3f; neighbours differ by median %.3f'%(q.min(),np.median(q),q.max(),q.std(),np.median(abs(np.diff(q)))))
