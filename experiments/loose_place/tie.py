"""Is there a chain of verified matches across a place once the frames extract left out are added? And if so, does mapping on from the larger part put the rest right?

  python tie.py <section folder> <video> <new work folder> <first image after the place> slug <clip>.json <recording folder> [--map] [--all]
COLMAP = the program. The section folder is not changed. --all: every left-out frame there instead of every second one."""
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "silent_fold"))
import check  # noqa: E402
from floorsplat.colmap import gather, model as cm, seam  # noqa: E402

flags = {a for a in sys.argv if a.startswith("--")}
sec, video, work, at, kind, *ref = [a for a in sys.argv[1:] if a not in flags]
sec, work, ref = Path(sec), Path(work), SimpleNamespace(kind=kind, ref=ref)
work.mkdir(parents=True, exist_ok=True)
log = open(work / "colmap.log", "a")


def colmap(*a):
    subprocess.run([os.environ["COLMAP"], *map(str, a)], stdout=log, stderr=subprocess.STDOUT, check=True)


def chain(db, frames, k):
    """Matches at the weakest link of the best chain from the kept frames before the place to those after it (images at most AHEAD apart); 0 = no chain."""
    con = sqlite3.connect(db)
    name = dict(con.execute("SELECT image_id, name FROM images"))
    order = {n: i for i, n in enumerate(sorted(name.values(), key=gather.number))}
    links = []
    for pid, rows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= 15"):
        j = pid % 2147483647
        a, b = name[(pid - j) // 2147483647], name[j]
        if abs(order[a] - order[b]) <= gather.AHEAD:
            links.append((rows, a, b))
    con.close()
    up = {**{n: "L" for n in frames[max(0, k - 20):k]}, **{n: "R" for n in frames[k:k + 20]}}

    def root(n):
        while n in up:
            n = up[n]
        return n
    for rows, a, b in sorted(links, reverse=True):
        a, b = root(a), root(b)
        if {a, b} == {"L", "R"}:
            return rows
        if a != b:                        # L and R stay roots
            up.update({b: a} if a in ("L", "R") else {a: b})
    return 0


m = gather.models_in(sec / "colmap/sparse")[0][1]
frames = sorted((f.name for f in (sec / "frames").glob("*.jpg")), key=gather.number)
k = frames.index(at)
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
if "--all" in flags:
    gather.PER_S = fps
db = work / "db.db"
if not (work / "matched").exists():
    db.unlink(missing_ok=True)
    img = work / "frames"
    img.mkdir(exist_ok=True)
    for f in img.iterdir():
        f.unlink()
    for f in frames:
        gather.link(sec / "frames" / f, img / f)
    gather.copy_db(sec / "colmap/db.db", db)
    print(at, "fps", round(fps, 1), "before: weakest link of the best chain", chain(db, frames, k))
    want, new, i = gather.wanted(frames, [k - 1], fps), [], 0
    while want and i <= max(want) and cap.grab():
        if i in want:
            x = cap.retrieve()[1]
            f = img / f"f_x_{i:06d}.jpg"
            cv2.imwrite(str(f), x, [1, 95])
            new.append(gather.rename(f, frames))
        i += 1
    (work / "new.txt").write_text("\n".join(new) + "\n")
    (work / "pairs.txt").write_text("\n".join(f"{a} {b}" for a, b in gather.neighbours(frames, new)) + "\n")
    colmap("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", work / "new.txt", "--ImageReader.existing_camera_id", next(iter(m.cameras)))
    colmap("matches_importer", "--database_path", db, "--match_list_path", work / "pairs.txt", "--match_type", "pairs")
    (work / "matched").touch()
new = (work / "new.txt").read_text().split()
con = sqlite3.connect(db)
feats = dict(con.execute("SELECT name, rows FROM images JOIN keypoints USING (image_id)"))
con.close()
print("added", len(new), "features of added", [feats.get(n) for n in new][:60])
print("after: weakest link of the best chain", chain(db, frames, k))
if "--map" in flags:
    _, e, r = check.errors(m, ref)
    print("before:", len(m.images), "images,", ((e > 1) | (r > 10)).sum(), "off")
    first = {n for n in gather.names_of(m) if gather.number(n) < gather.number(at)}
    rest = gather.names_of(m) - first
    drop = min(first, rest, key=len)
    part, out = work / "part", work / "sparse"
    if not (out / "images.bin").exists():
        cm.write_model(cm.remove_images(m, drop)[0], part)
        out.mkdir(exist_ok=True)
        t = time.time()
        colmap("mapper", "--database_path", db, "--image_path", work / "frames", "--input_path", part, "--output_path", out, *gather.LOOSE)
        print(f"mapped on in {time.time() - t:.0f} s")
    big = cm.read_model(out)
    s = seam.check(big, db)
    got, _ = cm.remove_images(big, set(new))
    n, e, r = check.errors(got, ref)
    off = (e > 1) | (r > 10)
    back = np.array([x in drop for x in n])
    print(f"kept {len(m.images) - len(drop)}, now {len(n)} images, {off.sum()} off (max {e.max():.1f} m), brought back {back.sum()}, of them off {off[back].sum()}, median {np.median(e[back]) if back.any() else -1:.2f} m")
    print("seam.py: wrong", s.get("wrong"), "loose", s.get("loose"), "bent", gather.bent(got, sec / "frames"))
