"""Does one part of a section stand in the way of what another part saw? Judged from the registered model alone, no reference.

A part laid in the wrong place, or bent into its neighbour, puts its walls where other images looked right through. seam.py asks
the matches of images filmed right after each other and bend.py the vertical edges; this asks the empty space, so it also sees
parts that moved without turning (experiments/fold180).

1 pairs   3D points that lie inside the view of an image that did not match them. The image's own points around that spot say how far it saw:
          the point agrees with one of them, or stands clearly in front of all of them (in the way)
2 cuts    for every place between two consecutive images: points seen only on one side against images of the other side
3 blocked where many images (MIN_IMAGES) have more points in the way than agreeing ones, and those are many different points (MIN_POINTS)
A part laid exactly on a corridor that looks the same is not seen: there everything agrees.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from floorsplat.colmap.model import Model
from floorsplat.colmap.pair_verify import camera_to_cv

NEAR = 4                 # own points around the spot; all of them must lie behind a point that is in the way
RADIUS = 0.035           # they lie within this share of the image width
FRONT = 0.75             # in the way: nearer than this times the depth of each of them
SAME = 0.12              # agrees: depth of one of them within this (log)
REACH = 0.9              # points beyond 1.3 times this quantile of the image's own depths are left out
MIN_TRACK = 3            # images that see a point
MAX_ERROR = 4.0          # px
MIN_OWN = 30             # own points an image needs
LEAST = 20               # points in the way or agreeing, for an image to count at a cut
MIN_IMAGES = 10
MIN_POINTS = 100
MAX_IMAGES = 600         # images that look (evenly spread); the points of all count
TRY = 40                 # cuts whose points are counted, those with the most images first


def pairs(m: Model) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Image names in video order, first and last image of every point, and image, point, in the way (else agrees)."""
    ims = sorted(m.images.values(), key=lambda im: im.name)
    at = {im.id: k for k, im in enumerate(ims)}
    pts = [p for p in m.points.values() if len(p.track) >= MIN_TRACK and p.error < MAX_ERROR]
    idx = {p.id: k for k, p in enumerate(pts)}
    X = np.array([p.xyz for p in pts]).reshape(-1, 3)
    seen = [[at[i] for i in p.track[:, 0].tolist() if i in at] or [0] for p in pts]
    first, last = np.array([min(s) for s in seen], int), np.array([max(s) for s in seen], int)
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    look = np.unique(np.linspace(0, len(ims) - 1, min(len(ims), MAX_IMAGES)).round().astype(int)) if ims else []
    for i in look:
        im = ims[i]
        cam = m.cameras[im.camera_id]
        K = camera_to_cv(cam)[0]
        Y = X @ im.R.T + im.t
        z = Y[:, 2]
        own = np.array([idx[p] for p in im.pid[im.pid >= 0].tolist() if p in idx], int)
        own = own[z[own] > 0]
        if len(own) < MIN_OWN:
            continue
        k = np.flatnonzero((z > 1e-6) & (z < 1.3 * np.quantile(z[own], REACH)) & ((first > i) | (last < i)))

        def px(q):
            return Y[q, :2] / z[q, None] * (K[0, 0], K[1, 1]) + (K[0, 2], K[1, 2])
        uv = px(k)
        inside = (uv > 0).all(1) & (uv < (cam.width, cam.height)).all(1)
        k, uv = k[inside], uv[inside]
        if not len(k):
            continue
        d, j = cKDTree(px(own)).query(uv, k=NEAR, distance_upper_bound=RADIUS * cam.width)
        ok = np.isfinite(d).all(1)
        k, j = k[ok], j[ok]
        r = z[k][:, None] / z[own][j]
        bad = (r < FRONT).all(1)
        use = bad | (np.abs(np.log(r)) < SAME).any(1)
        out.append((np.full(int(use.sum()), i), k[use], bad[use]))
    i, p, b = (np.concatenate([o[c] for o in out]) if out else np.zeros(0, int) for c in range(3))
    return [im.name for im in ims], first, last, i.astype(int), p.astype(int), b.astype(bool)


def judge(names: list[str], first, last, i, p, bad) -> dict:
    """{"images": how many looked into something at the worst cut, "points": different points in the way there, "after",
    "before": the two images of that cut, "blocked": enough of both}."""
    n = len(names)
    out = {"blocked": False, "images": 0, "points": 0}
    if n < 2 * MIN_IMAGES:
        return {"skipped": f"{n} images"}
    # counts[i, k]: points against image i at the cut between images k and k + 1
    count = []
    for on in (bad, ~bad):
        c = np.zeros((n, n), np.int32)
        later = on & (first[p] > i)                # counts at the cuts i .. first - 1
        np.add.at(c, (i[later], first[p[later]] - 1), 1)
        after = np.cumsum(c[:, ::-1], 1)[:, ::-1]
        c[:] = 0
        earlier = on & (last[p] < i)               # counts at the cuts last .. i - 1
        np.add.at(c, (i[earlier], last[p[earlier]]), 1)
        before = np.cumsum(c, 1)
        k = np.arange(n)
        count.append(np.where(k[None] >= k[:, None], after, before))
    hit = (count[0] + count[1] >= LEAST) & (count[0] > count[1])
    images = hit[:, :-1].sum(0)
    for k in np.argsort(-images, kind="stable")[:TRY]:
        if images[k] < MIN_IMAGES:
            break
        q = bad & hit[i, k] & np.where(i <= k, first[p] > k, last[p] <= k)
        points = len(np.unique(p[q]))
        if points > out["points"]:
            out = {"blocked": points >= MIN_POINTS, "images": int(images[k]), "points": points,
                   "after": names[k], "before": names[k + 1]}
    return out


def check(m: Model) -> dict:
    return judge(*pairs(m))
