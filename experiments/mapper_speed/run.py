"""Register one section with COLMAP's incremental mapper on one CPU core and print its CPU time (experiment, not used by floorsplat).
python run.py <db.db> <images> <out> <first:last frame> <seed> [mapper options]
Keeps only the matches inside the section (images named by frame number); the given database is not changed."""
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

src, images, out, part, seed, *opts = sys.argv[1:]
lo, hi = map(int, part.split(":"))
out = Path(out)
(out / "sparse").mkdir(parents=True)
db = Path(shutil.copy(src, out / "db.db"))
c = sqlite3.connect(db)
keep = {i for i, n in c.execute("select image_id, name from images") if lo <= int(Path(n).stem) < hi}
M = 2147483647                                                          # COLMAP: pair_id = id1 * M + id2
for t in ("matches", "two_view_geometries"):
    c.executemany(f"delete from {t} where pair_id = ?", [
        (p,) for p, in c.execute(f"select pair_id from {t}").fetchall() if not {p % M, (p - p % M) // M} <= keep])
c.commit()
c.close()
r = subprocess.run(["taskset", "-c", "3", os.environ.get("COLMAP", "colmap"), "mapper", "--database_path", str(db), "--image_path", images,
                    "--output_path", str(out / "sparse"), "--Mapper.num_threads", "1", "--Mapper.random_seed", seed, *opts],
                   env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, capture_output=True, text=True)
(out / "log.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
u = resource.getrusage(resource.RUSAGE_CHILDREN)
print(part, "seed", seed, *opts, "exit", r.returncode, f"CPU {u.ru_utime + u.ru_stime:.0f} s")
