"""Bring finished registrations up to date without mapping again: the register step itself runs (register.gather_parts, undistort), only its
mapping is replaced by the models that are there. args: project folder, sections (comma list). The section's data folder is made anew."""
import json,sys,shutil,time; from pathlib import Path
from floorsplat.project import Project; from floorsplat.stages.base import StageContext; from floorsplat.stages.register import Register
P=Project(Path(sys.argv[1])); want=sys.argv[2].split(',')
for sec,paths in P.sections():
    if sec.name not in want: continue
    c=paths.colmap; info=json.load(open(c/'register.json')); info.pop('registered',None); mine=c/'finished'; t=time.time()
    if not mine.exists(): shutil.copytree(paths.sparse,mine)
    def kept(self,ctx,once,*a,**k): shutil.rmtree(ctx.paths.sparse,ignore_errors=True); shutil.copytree(mine,ctx.paths.sparse); return dict(info)
    Register._map_with_retries=kept; (c/'mapper.done').unlink(missing_ok=True); shutil.rmtree(paths.data,ignore_errors=True)
    r=Register().run(StageContext(P,sec,paths,lambda m:print(sec.name,m,flush=True))); i=json.load(open(c/'register.json'))
    print(json.dumps(dict(sec=sec.name,ok=r.ok,sec_s=round(time.time()-t),registered=i['registered'],gather=i.get('gather'))),flush=True)
