"""Relative size of v13e and v13d by the clip over both sections, without the images it placed wrong (before second 87), beside bridge.py's. args: bridge=clip ... """
import sys,numpy as np; from sfm4 import cams; from ref import sim
from ref import at
for f in ('0','1067'):
    A,B=cams(f'rf/v13d_{f}/m','fw/clips/v13d.mp4.txt'),cams(f'rf/v13e_{f}/m','fw/clips/v13e.mp4.txt')
    for a in sys.argv[1:]:
        D,u=cams(*a.split('=')); L=[]
        for (C,t),lo in ((A,90),(B,0)):
            for hi in (999,):
                k=(t>=max(lo,u[0]))&(t<=min(u[-1],114)); Y=np.stack([np.interp(t[k],u,D[:,j]) for j in range(3)],1); s,R,o=sim(C[k],Y); L.append(s); e=np.linalg.norm(s*C[k]@R.T+o-Y,axis=1); m=sim(C[k],at('13','iphone/arkit.csv',t[k]))[0]/s; L.append((100*m*np.median(e),100*m*e.max()))
        print('sections f',f,a[:30],'B per A %.4f'%(L[0]/L[2]),'misfit cm A %.1f/%.1f B %.1f/%.1f'%(*L[1],*L[3]))
