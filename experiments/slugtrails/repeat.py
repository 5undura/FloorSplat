"""How much of a registration is chance: COLMAP's mapper again on the same features and matches with other seeds. Run from the work folder.
args: floor, project folder, sections (comma list), seeds (comma list). Env COLMAP. One line per run: images in the largest model, and how many of
them are more than 0.5 m from the reference after the robust similarity."""
import sys,os,json,shutil,subprocess; F,P0,N,K=sys.argv[1:5]; sys.argv=['score',F,P0,'x']; from score import *
for n in N.split(','):
    for k in K.split(','):
        c=(P/'sections'/n/'colmap').resolve(); w=Path(f'{F}_repeat')/f'{P0.replace("/","_")}_{n}_{k}'; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); shutil.copy(c/'db.db',w/'db.db')
        subprocess.run([os.environ['COLMAP'],'mapper','--database_path',w/'db.db','--image_path',P/'sections'/n/'frames','--output_path',w,'--Mapper.ba_global_function_tolerance','1e-7',
          '--Mapper.ba_local_function_tolerance','1e-7','--default_random_seed',k,'--Mapper.random_seed',k],stdout=open(w/'log','w'),stderr=subprocess.STDOUT)
        L=sorted((cm.read_model(d) for d in w.iterdir() if (d/'images.bin').exists()),key=lambda m:-len(m.images)); m=L[0]; I=list(m.images.values()); C,R=cams(I); p,Rg=gt(n,[i.name for i in I]); _,e,rot=fit(C,R,p,Rg)
        print(json.dumps(dict(sec=n,seed=int(k),models=[len(x.images) for x in L][:6],of=len(list((P/'sections'/n/'frames').glob('*.jpg'))),err_med_m=round(float(np.median(e)),2),wrong=int((e>.5).sum()))),flush=True); shutil.rmtree(w)
