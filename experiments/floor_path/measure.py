"""Size of the ADVIO sections from the camera height, and whether a wrong size carries a warning.

Run it in the folder of ../corridor (sections registered in w/p). Factor = size given / reference size, as if the camera had been
at the assumed 1.4 m. Then the same with a share of the points above the floor mirrored under it (a polished floor)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corridor"))
from gt import P, cm, fit, handeye, mdir  # noqa: E402  (also puts src/ on the path)
from floorsplat.colmap import scale_cue as sc  # noqa: E402
from floorsplat.colmap.pair_verify import level_rotation  # noqa: E402

H = 1.4
names = [d.name for d in sorted(P.iterdir()) if (mdir(d.name)[0] / "images.bin").exists()]
XX = handeye(names)[0]
S = []
for n in names:
    m = cm.read_model(mdir(n)[0])
    s, _, _, e, _, C, _ = fit(n, XX)
    if np.median(e) > 0.6:                                   # broken registration: no size to compare
        continue
    Q = level_rotation(np.array([i.R.T for i in sorted(m.images.values(), key=lambda i: i.name)]), C)
    pts = list(m.points.values())
    S.append((n, C @ Q.T, np.array([p.xyz for p in pts]) @ Q.T, np.array([len(p.track) for p in pts]), H / s))
for share in (0, .05, .15, .4):
    rng, out = np.random.default_rng(1), []
    for n, C, X, tl, true in S:
        cz = np.median(C[:, 2])
        k = (X[:, 2] > cz - .7 * true) & (rng.random(len(X)) < share)
        M = X[k] * [1, 1, -1] + [0, 0, 2 * (cz - true)]
        r = sc.measure_floor_any_unit(C, np.r_[X, M + rng.normal(0, .01 * true, M.shape)], np.r_[tl, tl[k]], H)
        h = H / r["unit_guess"]
        if r.get("ok"):
            h = cz - r["floor_z"] if .5 < (cz - r["floor_z"]) / r["cam_height"] < 2 else r["cam_height"]
        out.append((true / h, bool(r.get("ok")) and not r.get("unsure")))
        if not share:
            print(f"{n}: x{true / h:.2f} {r.get('from', '')} {'' if out[-1][1] else 'WARNED'}")
    e, silent = np.abs(np.log([x for x, _ in out])), np.array([q for _, q in out])
    print(f"mirrored {share:.0%}: {len(e)} sections, within 10% {(e < np.log(1.1)).sum()}, 15% {(e < np.log(1.15)).sum()}, warned "
          f"{(~silent).sum()}; over 1.3x without a warning {((e > np.log(1.3)) & silent).sum()}, worst x{np.exp(e.max()):.2f}")
