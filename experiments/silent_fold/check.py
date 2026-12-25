"""Reference error of a registered section next to what colmap/seam.py says about it, and mapping it again.

  python check.py advio <clip>.mp4.txt <model> <db.db>                 (run in the work folder of ../corridor)
  python check.py slug <clip>.json <recording folder> <model> <db.db>  (clips as in ../slugtrails)
  python check.py apt0 <folder with *.pose.txt> <model> <db.db>
  ... --remap <new folder> [--seed N] [--cut]     map again first (COLMAP = the program). --cut leaves out pairs of images far
                                                  apart in the video that cross a place seam.py calls wrong
"""
import argparse
import glob
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).parents[1] / "corridor"))
from floorsplat.colmap import model as cm, seam  # noqa: E402


def number(name):
    return int(Path(name).stem.split("_")[-1])


def truth(a, names):
    """Reference camera positions and camera-to-world rotations of the images."""
    no = np.array([number(x) for x in names])
    if a.kind == "advio":
        import gt
        v, first, _ = map(int, Path(a.ref[0]).read_text().split())
        if v not in gt.fr:
            gt.fr[v] = np.loadtxt(f"z/{v}/advio-{v}/iphone/frames.csv", delimiter=",")[:, 0]
        p, R = gt.gt(v, gt.fr[v][first + no])
        return p, R @ np.diag([1.0, -1, -1])
    if a.kind == "apt0":
        T = np.array([np.loadtxt(glob.glob(f"{a.ref[0]}/*{n:06d}.pose.txt")[0]) for n in no])
        T[~np.isfinite(T).all((1, 2))] = np.nan
        return T[:, :3, 3], T[:, :3, :3]
    r = Path(a.ref[1])
    T, t, frames = (np.load(r / x) for x in ("gt_aligned_camera/trajectory_transforms.npy",
                    "gt_aligned_camera/trajectory_timestamps.npy", "rgb/camera-rgb_frame_timestamps.npy"))
    k = np.array(json.loads(Path(a.ref[0]).read_text()))[no]
    G = T[np.abs(t[None] - frames[k][:, None]).argmin(1)]
    return G[:, :3, 3], G[:, :3, :3]


def errors(m, a):
    """Per image (video order) meters and degrees off, after fitting the largest part of the section that agrees."""
    ims = sorted(m.images.values(), key=lambda i: i.name)
    C, R = np.array([i.center for i in ims]), np.array([i.R.T for i in ims])
    p, Rg = truth(a, [i.name for i in ims])
    Gi = Rg @ np.transpose(R, (0, 2, 1))
    A = Ro.from_matrix(Gi)
    best = None
    for i in range(0, len(C), max(1, len(C) // 60)):
        k = (A * A[i].inv()).magnitude() < np.radians(8)
        for _ in range(8):
            if k.sum() < 5:
                break
            G = Ro.from_matrix(Gi[k]).mean().as_matrix()
            Q = C @ G.T
            q, g = Q[k] - Q[k].mean(0), p[k] - p[k].mean(0)
            s = (q * g).sum() / max((q * q).sum(), 1e-12)
            e = np.linalg.norm(s * Q + (p[k] - s * Q[k]).mean(0) - p, axis=1)
            r = np.degrees(Ro.from_matrix(G.T @ Gi).magnitude())
            k2 = (e < max(2.5 * np.median(e[k]), 0.3)) & (r < 8)
            if (k2 == k).all():
                break
            k = k2
        if k.sum() >= 5 and (best is None or k.sum() > best[0]):
            best = (k.sum(), e, r)
    return [i.name for i in ims], best[1], best[2]


def remap(m, a):
    out = Path(a.remap)
    (out / "sparse").mkdir(parents=True)
    src, db = sqlite3.connect(f"file:{Path(a.db).resolve()}?mode=ro", uri=True), sqlite3.connect(out / "db.db")
    src.backup(db)
    if a.cut:
        name = dict(db.execute("SELECT image_id, name FROM images"))
        at = {i: k for k, i in enumerate(sorted(name, key=name.get))}
        by = {n: i for i, n in name.items()}
        places = [at[by[w["after"]]] + 0.5 for w in seam.check(m, Path(a.db)).get("wrong", [])]
        drop = []
        for (pid,) in db.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            j = pid % 2147483647
            x, y = sorted((at[(pid - j) // 2147483647], at[j]))
            if y - x > seam.NEAR and any(x < k < y for k in places):
                drop.append((pid,))
        db.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop)
        db.commit()
        print("pairs left out:", len(drop))
    db.close()
    t = time.time()
    with open(out / "log", "w") as log:
        subprocess.run([os.environ["COLMAP"], "mapper", "--database_path", out / "db.db", "--image_path", ".",
                        "--output_path", out / "sparse", "--Mapper.ba_global_function_tolerance", "1e-7",
                        "--Mapper.ba_local_function_tolerance", "1e-7",
                        *(["--Mapper.random_seed", str(a.seed)] if a.seed else [])],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    n = sorted(((cm.count_images(d), str(d)) for d in (out / "sparse").iterdir()), reverse=True)
    print(f"mapped in {time.time() - t:.0f} s, models {[k for k, _ in n]}")
    return cm.read_model(Path(n[0][1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["advio", "slug", "apt0"])
    ap.add_argument("ref", nargs="+")
    ap.add_argument("model")
    ap.add_argument("db")
    ap.add_argument("--remap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cut", action="store_true")
    a = ap.parse_args()
    m = cm.read_model(Path(a.model))
    if a.remap:
        m = remap(m, a)
    names, e, r = errors(m, a)
    off = (e > 1) | (r > 10)
    t = time.process_time()
    j = seam.check(m, Path(a.db))
    print(f"{len(names)} images, {off.sum()} off by over 1 m or 10 degrees, median {np.nanmedian(e):.2f} m, "
          f"max {np.nanmax(e):.1f} m, first off: {names[int(off.argmax())] if off.any() else '-'}, reprojection "
          f"{m.mean_reproj_error():.3f} px")
    print(f"seam.py ({time.process_time() - t:.0f} s): wrong {j.get('wrong')} loose {j.get('loose')}")
