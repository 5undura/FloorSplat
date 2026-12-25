"""Size and fit of an SfM model against the four trackers, whole and in windows. args: model=clip.txt ..."""
import sys,numpy as np; from pathlib import Path; from ref import sim; from four import track
from floorsplat.colmap import model as cm
def cams(d,clip):
    v,i,j=map(int,open(clip).read().split()); f=np.loadtxt(f'z/{v}/advio-{v}/iphone/frames.csv',delimiter=',')[:,0]; I=sorted(cm.read_images(Path(d)).values(),key=lambda x:x.name)
    return np.array([x.center for x in I]),f[[i+int(Path(x.name).stem.split('_')[-1]) for x in I]]
if __name__=='__main__':
    K=('ARKit','ADVIO','Tango','ARCore')
    for a in sys.argv[1:]:
        d,c=a.split('='); C,t=cams(d,c); s0={k:sim(C,track(k,t)) for k in K}; print(d,'images',len(C),'t %.0f-%.0f'%(t[0],t[-1])); 
        for k in K: q=s0[k]; e=np.linalg.norm(q[0]*C@q[1].T+q[2]-track(k,t),axis=1); print('   %s metres per unit %.4f misfit %.2f/%.2f m'%(k,q[0],np.median(e),e.max()),'windows:',end=' '); print(*['%d:%.3f'%(x,sim(C[m],track(k,t[m]))[0]/q[0]) for x in np.arange(np.floor(t[0]),t[-1]-5,3) for m in [(t>=x)&(t<x+6)] if m.sum()>8])
