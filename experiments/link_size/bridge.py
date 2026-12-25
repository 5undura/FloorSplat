"""Relative size of two sections through a third reconstruction that covers the end of one and the start of the other (same video).
Sizes compared by camera paths at the same times. args: model=clip (A) model=clip (B) model=clip (bridge)"""
import sys,numpy as np; from ref import sim,at; from sfm4 import cams; 
VID=open(sys.argv[1].split('=')[1]).read().split()[0]; ARK=lambda t:at(VID,'iphone/arkit.csv',t)
P=[cams(*a.split('=')) for a in sys.argv[1:4]]
def path(C,t,q): return np.stack([np.interp(q,t,C[:,k]) for k in range(3)],1)
def common(X,Y,lo=-1e9,hi=1e9,gap=.6):
    (C,t),(D,u)=X,Y; q=t[(t>max(u[0],lo))&(t<min(u[-1],hi))]; k=np.searchsorted(u,q); q=q[(u[np.clip(k,1,len(u)-1)]-u[np.clip(k,1,len(u)-1)-1])<gap]; return C[np.isin(t,q)],path(D,u,q),q
L=[]
for X,n in((P[0],'A'),(P[1],'B')):
    a,b,q=common(X,P[2]); s,R,o=sim(a,b); e=np.linalg.norm(s*a@R.T+o-b,axis=1); m=sim(a,ARK(q))[0]; L.append(s); h=np.median(q)
    print(n,'common images',len(q),'%.0f-%.0f s'%(q[0],q[-1]),'units of the bridge per unit %.4f'%s,'misfit cm (ARKit size) median %.1f max %.1f'%(100*np.median(e)*m/s,100*e.max()*m/s),'windows',*['%d:%.3f'%(x,sim(a[k],b[k])[0]/s) for x in np.arange(np.floor(q[0]),q[-1]-3,3) for k in [(q>=x)&(q<x+5)] if k.sum()>8])
print('B units per A unit by the bridge %.4f'%(L[0]/L[1])); 
if VID=='13':
    from four import track
    for k in('ARKit','ADVIO','Tango'): print('  by',k,'%.4f'%(sim(P[0][0],track(k,P[0][1]))[0]/sim(P[1][0],track(k,P[1][1]))[0]))
