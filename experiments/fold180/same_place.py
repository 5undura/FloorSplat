"""Do images that stand in the same place and look the same way in the model, but were filmed far apart, match when asked?
python same_place.py <model> <db.db> <new work folder>      (COLMAP = the program; the database is copied, not changed)"""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

from floorsplat.colmap import auto_place, model as cm

model, db, work = map(Path, sys.argv[1:4])
MAX_ID = 2147483647
m = cm.read_model(model)
I = sorted(m.images.values(), key=lambda i: i.name)
C, R = np.array([i.center for i in I]), np.array([i.R.T for i in I])
M = auto_place.section_frame(m)[0]
D = np.linalg.norm(C[:, None] - C[None], axis=2) * np.cbrt(np.linalg.det(M[:3, :3]))
k = np.arange(len(I))
P = np.argwhere((D < 1) & (R[:, :, 2] @ R[:, :, 2].T > np.cos(np.radians(20))) & (k[None] - k[:, None] > 20))
if not len(P):
    sys.exit("no such pairs")
total = len(P)
P = P[np.sort(np.random.default_rng(0).permutation(total)[:250])]
work.mkdir(parents=True)
a, b = sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True), sqlite3.connect(work / "db.db")
a.backup(b)
b.execute("DELETE FROM matches")
b.execute("DELETE FROM two_view_geometries")
b.commit()
(work / "pairs.txt").write_text("".join(f"{I[i].name} {I[j].name}\n" for i, j in P))
subprocess.run([os.environ["COLMAP"], "matches_importer", "--database_path", work / "db.db", "--match_list_path", work / "pairs.txt",
                "--match_type", "pairs"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
rows = dict(b.execute("SELECT pair_id, rows FROM two_view_geometries"))
b.close()
n = np.array([rows.get(min(I[i].id, I[j].id) * MAX_ID + max(I[i].id, I[j].id), 0) for i, j in P])
own = np.array([(i.pid >= 0).sum() for i in I])
print(f"{total} pairs, {len(P)} asked, {(n >= 15).mean():.0%} match, share of own 3D points "
      f"{np.median(n / np.maximum(np.minimum(own[P[:, 0]], own[P[:, 1]]), 1)):.2f}")
