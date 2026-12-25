"""What goes with a large size error of a right join? args: folder of ../false_joins"""
import os,sys,glob,pickle; sys.path.insert(0,sys.argv[1]); from ev import truth,T
import numpy as np; from scipy.stats import spearmanr
Q=[]
for f in sorted(glob.glob('sh/res/ap*.pkl')+glob.glob('sh/res/E2*.pkl')):
    r=pickle.load(open(f,'rb')); g=r['rec']
    if r['S'] is None or r['why']: continue
    t=truth(r)
    if t is None or t['m']>3: continue
    L=np.linalg.norm(np.ptp(T[r['b']][3],0)); Q.append((abs(np.log(t['size'])),g['votes'],g['spread_m'],g['spread_m']/L,g['share'],g['images_a'],g['images_b'],g['resid_cm']['rms'],g['err'],g['votes']*g['spread_m']**2))
Q=np.array(Q); print(len(Q))
for k,n in enumerate(['votes','spread','spread/section','share','images_a','images_b','resid','err','votes*spread^2'],1): s=spearmanr(Q[:,0],Q[:,k]); print(n,'rank correlation %.2f p %.2f'%(s[0],s[1]))
for lo,hi in ((0,60),(60,150),(150,600),(600,9999)): m=(Q[:,1]>=lo)&(Q[:,1]<hi); print('votes',lo,hi,m.sum(),'size error median %.3f max %.3f'%(np.median(Q[m,0]),Q[m,0].max()))
