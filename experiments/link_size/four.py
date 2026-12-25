"""Four tracks of the same walk (one rig): size of each against their common mean in windows. args: start end width"""
import os,sys,numpy as np; from ref import sim; X=os.environ.get('REF13','ref13')
F={'ARKit':'z/13/advio-13/iphone/arkit.csv','ADVIO':'z/13/advio-13/ground-truth/pose.csv','ARCore':X+'/advio-13/pixel/arcore.csv','Tango':X+'/advio-13/tango/raw.csv','TangoAL':X+'/advio-13/tango/area-learning.csv'}
G={k:np.loadtxt(f,delimiter=',') for k,f in F.items()}
def track(k,t): g=G[k]; return np.stack([np.interp(t,g[:,0],g[:,i]) for i in(1,2,3)],1)
if __name__=='__main__':
    a,b,w=map(float,sys.argv[1:4]); print('window extent',*F)
    for x in np.arange(a,b-w+.1,w/2):
        t=np.arange(x,x+w,.05); T={k:track(k,t) for k in F}; r=[sim(T[k],T['Tango']) for k in F]; e=[np.median(np.linalg.norm(q[0]*T[k]@q[1].T+q[2]-T['Tango'],axis=1)) for k,q in zip(F,r)]
        print('%.0f-%.0f'%(x,x+w),'%.1f m'%np.linalg.norm(np.ptp(T['Tango'],0)),*['%.3f(%.2f)'%(1/q[0],z) for q,z in zip(r,e)])
