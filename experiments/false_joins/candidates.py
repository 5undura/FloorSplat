"""Refused places are places the same search found: how many of the wrong ones would the missing-match share flag? args: [least votes]"""
from miss import *; from sweep import at,G
lo=int(sys.argv[1]) if len(sys.argv)>1 else 8
for f in sorted(glob.glob('sh/res/*.pkl')):
    r=pickle.load(open(f,'rb')); g=r['rec']
    if r['S'] is None or g.get('votes',0)<lo: continue
    t=truth(r)
    if t is None: continue
    print('JOIN' if not r['why'] else 'refused',r['a'],r['b'],r['t'],'votes',g['votes'],'share',g['share'],'off',round(t['m'],1),round(t['rot']),[at(r,r['S'],r['sA'],x,y) for x,y in G])
