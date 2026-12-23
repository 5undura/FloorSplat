"""Independent registration of one section from the whole flat's database. args: first:last frame ..."""
import os, sqlite3, shutil, subprocess, sys
from pathlib import Path
H=Path(os.environ['FLAT_WORK'])
def go(lo,hi):
    d=H/'ind'/f'{lo}_{hi}'; 
    if (d/'und/sparse/images.bin').exists(): return
    shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); shutil.copy(H/'sfm/db.db',d/'db.db')
    c=sqlite3.connect(d/'db.db'); keep={i for i,n in c.execute('select image_id,name from images') if lo<=int(n[:6])<hi}
    for t in ('matches','two_view_geometries'):
        bad=[(p,) for p,in c.execute(f'select pair_id from {t}') if not ({p%2147483647,(p-p%2147483647)//2147483647}<=keep)]
        c.executemany(f'delete from {t} where pair_id=?',bad)
    c.commit(); c.close(); (d/'g').mkdir()
    r=subprocess.run([os.environ.get('COLMAP','colmap'),'global_mapper','--database_path',d/'db.db','--image_path',H/'sfm/img','--output_path',d/'g'],capture_output=True)
    subprocess.run([os.environ.get('COLMAP','colmap'),'image_undistorter','--image_path',H/'sfm/img','--input_path',d/'g/0','--output_path',d/'und'],check=True,capture_output=True)
    (d/'db.db').unlink(); print(lo,hi,len(list((d/'und/images').iterdir())),flush=True)
for a in sys.argv[1:]: go(*map(int,a.split(':')))
