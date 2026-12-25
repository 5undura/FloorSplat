"""../corridor/pairs.py with ALIKED instead of SIFT for the placement only. Run in the folder of ../corridor. Env COLMAP.
args: <config, see flat.py> <13d:17c,...>. Answers: w/pairs_first<config>.jsonl"""
import sys,runpy,functools; from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parents[1]/'src'),str(H.parent/'corridor')]
from floorsplat.colmap import auto_place as ap
def feats(c):
    """n16 | n32 [lowest feature score] - lg | bf [lowest match score]"""
    x,y=c.split('-'); t={'n16':'ALIKED_N16ROT','n32':'ALIKED_N32'}[x[:3]]; m={'lg':('LIGHTGLUE','lightglue_min_score','0.1'),'bf':('BRUTEFORCE','brute_force_min_cossim','0.85')}[y[:2]]
    return ['--FeatureExtraction.type',t,'--AlikedExtraction.min_score',x[3:] or '0.2'],['--FeatureMatching.type','ALIKED_'+m[0],'--AlikedMatching.'+m[1],y[2:] or m[2]]
if __name__=='__main__':
    c=sys.argv[1]; e,m=([],[]) if c=='sift' else feats(c); ap.place=functools.partial(ap.place,extract_args=e,match_args=m)
    sys.argv=['pairs.py','first',sys.argv[2],c]; runpy.run_path(str(H.parent/'corridor'/'pairs.py'))
