from harness import *; from trials import T
def load(d,n):
    f=H/d/(n+'.pkl'); return pickle.load(open(f,'rb')) if f.exists() else None
def sig(r,n):
    s=r['S'][n]; M=np.asarray(s['M']); C=s['C0']@M[:3,:3].T+M[:3,3]; e=np.linalg.norm(C-s['C1'],axis=1); size=np.linalg.norm(C-C.mean(0),axis=1).max(); v=sl.compare(M,s['init']); sh=s['C0']@s['init'][:3,:3].T+s['init'][:3,3]
    return dict(own=s['e_own'],start=s['e_start'],init=s['e_init'],final=s['e_final'],bend=round(float(np.percentile(e,90)),2),of=round(float(np.percentile(e,90)/size),3),scale=v['scale'],weak=bool(r['IA'].get(n,{}).get('weak')))
if __name__=='__main__':
    for n,t in T.items():
        a,b=load('res',n),load('res2',n)
        if not (a or b): continue
        print('##',n,t['kind'],t['split'],'|',(b or a)['rep'].get('shared_points'))
        for k in (b or a)['S']:
            for tag,r in (('old',a),('new',b)):
                if r and (k!=r['ref'] or sig(r,k)['of']>.02): q=sig(r,k); print('  ',k,tag,'start',q['start'],'init',q['init'],'final',q['final'],'bend',q['bend'],q['of'],'size after BA x',q['scale'],'weak' if q['weak'] else '')
