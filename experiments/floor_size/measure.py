"""Size of a section from the camera height, against a flat with sensor depth (data and registration: ../rigid_align).

Env FLAT_WORK = the folder of experiments/rigid_align. arg: a COLMAP model of the whole flat. Every stretch of 560 and 1,400
frames is cut out of it and measured alone, the old way (histogram peaks) and the new one (scale_cue.measure_floor_any_unit).
Factor = size it would give / true size, had the assumed camera height been the true one."""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorsplat.colmap import model as cm, rigid_align as ra, scale_cue as sc  # noqa: E402
from floorsplat.colmap.pair_verify import level_rotation, up_direction  # noqa: E402

W = Path(os.environ["FLAT_WORK"])
P = np.load(W / "P.npy")                                    # sensor poses, world from camera
# true camera height: the floor of the sensor depth
u, v = np.meshgrid(np.arange(20, 620, 20), np.arange(20, 460, 20))
D = []
for i in range(0, len(P), 40):
    d = np.asarray(Image.open(W / f"x/apt0/frame-{i:06d}.depth.png"), float)[v, u] / 1000
    k = (d > .3) & (d < 4)
    D.append(np.c_[(u[k] - 320) / 583 * d[k], (v[k] - 240) / 583 * d[k], d[k]] @ P[i, :3, :3].T + P[i, :3, 3])
D = np.concatenate(D)
up = up_direction(P[:, :3, :3], P[:, :3, 3])[0]
for sp in (.05, .02, .008):                                 # the direction with the sharpest heights
    e1 = np.cross(up, [1, 0, .1])
    e1 /= np.linalg.norm(e1)
    e2, best = np.cross(up, e1), (-1, up)
    for a in np.linspace(-1, 1, 9):
        for b in np.linspace(-1, 1, 9):
            n = up + sp * (a * e1 + b * e2)
            n /= np.linalg.norm(n)
            s = np.sort(np.bincount(((D @ n + 20) / .02).astype(int)))[-6:].sum()
            best = max(best, (s, n), key=lambda r: r[0])
    up = best[1]
h = np.bincount(((D @ up + 20) / .02).astype(int))
low = [p for p in np.argsort(-h)[:6] if p * .02 - 20 < np.median(P[:, :3, 3] @ up) - .6]
cam_h = P[:, :3, 3] @ up - ((max(low, key=lambda p: h[p]) + .5) * .02 - 20)

M = cm.read_model(Path(sys.argv[1]))
no = {i.id: int(i.name[:6]) for i in M.images.values()}
pts = list(M.points.values())
seen, X = [np.array([no[int(k)] for k in np.asarray(p.track)[:, 0]]) for p in pts], np.array([p.xyz for p in pts])
out = []
for lo in range(0, 8000, 500):
    for ln in (560, 1400):
        if lo + ln > len(P):
            continue
        I = sorted((i for i in M.images.values() if lo <= no[i.id] < lo + ln), key=lambda i: i.name)
        tl = np.array([((q >= lo) & (q < lo + ln)).sum() for q in seen])
        k, C, f = tl >= 2, np.array([i.center for i in I]), [no[i.id] for i in I]
        s, true = ra.umeyama(C, P[f, :3, 3])[0], np.median(cam_h[f])
        Q = level_rotation(np.array([i.R.T for i in I]), C)
        r = []
        for way in (sc._peak_floor_any_unit, sc.measure_floor_any_unit):
            m = way(C @ Q.T, X[k] @ Q.T, tl[k], 1.4)
            r.append(true / s / (m["cam_height"] if m.get("ok") else 1.4 / m["unit_guess"]))
        out.append(r)
        print(f"{lo}+{ln}: camera at {true:.2f} m, old x{r[0]:.2f}, new x{r[1]:.2f}", flush=True)
e = np.abs(np.log(out))
print(f"{len(e)} stretches, within 10%: old {(e[:, 0] < np.log(1.1)).sum()}, new {(e[:, 1] < np.log(1.1)).sum()}; "
      f"worst: old x{np.exp(e[:, 0].max()):.2f}, new x{np.exp(e[:, 1].max()):.2f}")
