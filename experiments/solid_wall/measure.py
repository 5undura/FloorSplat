"""Solid layer behind see-through walls: a made-up room, trained by Brush, before and after (README.md).

  python measure.py room <folder> [--double]            photos + start splats (for Brush: transforms.json, init.ply)
  python measure.py score <folder> <trained .ply>       table: as trained, solid layer, the same discs in photo colours

The pictures are drawn by this script, not by the code under test: splats sorted by depth, one after the other, SH included.
Held-out = every 8th photo (never used for colours), against the exact picture. Nearer = 24 made-up views closer to the walls.
Wall opacity = accumulated opacity of what lies less than 10 cm behind the wall surface, in the nearer views."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorsplat import plyio  # noqa: E402
from floorsplat.colmap import model as cm  # noqa: E402
from floorsplat.fillcore import solid_wall as sw  # noqa: E402
from floorsplat.walls.planes import Plane  # noqa: E402

W, H, F, HALF, L0 = 160, 120, 100.0, np.array([2.0, 1.5, 1.25]), 0.28209479177387814
y, x = np.mgrid[:H, :W]
RAY = np.stack([(x + .5 - W / 2) / F, (y + .5 - H / 2) / F, np.ones_like(x, float)], -1).reshape(-1, 3)


def paint(face, u, v):
    base = np.array([[.82, .80, .76], [.78, .80, .82], [.80, .78, .72], [.74, .79, .76], [.42, .34, .27], [.90, .90, .88]])
    c = base[face] * (1 + .06 * np.sin(1.3 * u + face) + .05 * np.cos(1.7 * v + 2 * face))[:, None]
    m = (np.abs(u - .3) < .45) & (np.abs(v + .1) < .35) & (face < 4)              # posters
    p = .5 + .4 * np.sign(np.sin(25 * u) * np.sin(25 * v))
    c[m] = np.stack([p, .7 * p + .1, 1 - p], 1)[m]
    c[face == 4] *= (.85 + .15 * np.sign(np.sin(8 * u)))[face == 4, None]
    return c


def picture(o, R):
    d, n = RAY @ R.T, np.arange(len(RAY))
    with np.errstate(divide="ignore"):
        t = np.where(d > 0, (HALF - o) / d, (-HALF - o) / d)
    ax = t.argmin(1)
    p, oth = o + d * t[n, ax][:, None], np.array([[1, 2], [0, 2], [0, 1]])[ax]
    c = paint(ax * 2 + (d[n, ax] > 0), p[n, oth[:, 0]], p[n, oth[:, 1]])
    r = d.copy()
    r[n, ax] *= -1
    lamp = np.array([0, 0, 1.1]) - p
    s = (r * lamp).sum(1) / np.linalg.norm(r, axis=1) / np.linalg.norm(lamp, axis=1)
    return c + .25 * np.clip(s, 0, 1)[:, None] ** 12                             # sheen


def view(rng, half, up):
    a, e = rng.uniform(0, 2 * np.pi), rng.uniform(-up, up)
    o = np.array([rng.uniform(*h) for h in half])
    f = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    r = np.cross(f, [0, 0, 1.])
    r /= np.linalg.norm(r)
    return o, np.stack([r, np.cross(f, r), f], 1)


def faces(spacing, off, jitter, rng):
    P, fa = [], []
    for ax in range(3):
        o, h = [k for k in range(3) if k != ax], HALF + off
        a, b = (m.ravel() for m in np.meshgrid(*[np.arange(-h[k] + spacing / 2, h[k], spacing) for k in o]))
        for s in (-1, 1):
            p = np.zeros((len(a), 3))
            p[:, o[0]], p[:, o[1]], p[:, ax] = a, b, s * h[ax]
            P.append(p + rng.normal(0, jitter, p.shape))
            fa.append(np.full(len(a), ax * 2 + (s > 0)))
    P, fa = np.concatenate(P), np.concatenate(fa)
    o, i = np.array([[1, 2], [0, 2], [0, 1]])[fa // 2], np.arange(len(P))
    return P, paint(fa, P[i, o[:, 0]], P[i, o[:, 1]])


def room(out: Path, double: bool):
    rng, frames = np.random.default_rng(0), []
    (out / "images").mkdir(parents=True)
    for i in range(96):
        o, R = view(rng, [(-1.3, 1.3), (-.9, .9), (-.5, .6)], .45)
        c = picture(o, R) * (rng.uniform(.94, 1.06) if i % 8 else 1)              # exposure drift
        im = np.clip(c + rng.normal(0, 2 / 255, c.shape), 0, 1)
        Image.fromarray((im * 255 + .5).astype(np.uint8).reshape(H, W, 3)).save(out / f"images/{i:03}.png")
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R * [1, -1, -1], o
        frames.append({"file_path": f"images/{i:03}.png", "transform_matrix": M.tolist()})
    layers = [faces(.085, 0, .04, rng)] + ([faces(.085, .20, .02, rng)] if double else [])
    P, c = (np.concatenate(v) for v in zip(*layers))
    s = plyio.make(len(P), plyio.brush_names(0))
    for i, k in enumerate("xyz"):
        s.data[k], s.data[f"scale_{i}"], s.data[f"f_dc_{i}"] = P[:, i], np.log(.05), (c[:, i] - .5) / L0
    s.data["rot_0"], s.data["opacity"] = 1, -.85
    plyio.write(out / "init.ply", s)
    (out / "transforms.json").write_text(json.dumps(dict(fl_x=F, fl_y=F, cx=W / 2, cy=H / 2, w=W, h=H, frames=frames)))


def draw(ply, o, R, wall_only=False):
    s = sw._splat_arrays(ply)
    P, C, O = s["P"], s["M"] @ s["M"].transpose(0, 2, 1), s["o"]
    X = (P - o) @ R
    v = np.flatnonzero((X[:, 2] > .03) & (O > 1 / 255) & (not wall_only or (np.abs(P) - HALF).max(1) < .10))
    v = v[np.argsort(X[v, 2])]
    d = P - o
    col = np.maximum(0, plyio.eval_sh(s["sh"].astype(float), d / np.linalg.norm(d, axis=1, keepdims=True)) + .5)
    z, J = X[v, 2], np.zeros((len(v), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = F / z
    J[:, 0, 2] = -F * np.clip(X[v, 0] / z, -.65 * W / F, .65 * W / F) / z
    J[:, 1, 2] = -F * np.clip(X[v, 1] / z, -.65 * H / F, .65 * H / F) / z
    J = J @ R.T
    S = J @ C[v] @ J.transpose(0, 2, 1)
    a, b, c = S[:, 0, 0] + .3, S[:, 0, 1], S[:, 1, 1] + .3
    det, k = a * c - b * b, np.sqrt(2 * np.log(255 * O[v]))
    u, w = F * X[v, 0] / z + W / 2, F * X[v, 1] / z + H / 2
    im, T = np.zeros((H, W, 3)), np.ones((H, W))
    x0, x1 = np.maximum(0, (u - k * np.sqrt(a)).astype(int)), np.minimum(W, (u + k * np.sqrt(a)).astype(int) + 2)
    y0, y1 = np.maximum(0, (w - k * np.sqrt(c)).astype(int)), np.minimum(H, (w + k * np.sqrt(c)).astype(int) + 2)
    for j in np.flatnonzero((x0 < x1) & (y0 < y1) & (det > 1e-24)):
        q = slice(y0[j], y1[j]), slice(x0[j], x1[j])
        dx, dy = np.arange(x0[j], x1[j]) + .5 - u[j], (np.arange(y0[j], y1[j]) + .5 - w[j])[:, None]
        al = np.minimum(.999, O[v[j]] * np.exp(-.5 * (c[j] * dx * dx + a[j] * dy * dy - 2 * b[j] * dx * dy) / det[j]))
        al[al < 1 / 255] = 0
        im[q] += (T[q] * al)[..., None] * col[v[j]]
        T[q] *= 1 - al
    return im.reshape(-1, 3), 1 - T.ravel()


def score(folder: Path, trained: Path):
    t, rng = plyio.read(trained), np.random.default_rng(5)
    poses = [np.array(f["transform_matrix"]) for f in json.loads((folder / "transforms.json").read_text())["frames"]]
    poses = [(M[:3, 3], M[:3, :3] * [1, -1, -1]) for M in poses]
    near = [view(rng, [(-1.75, 1.75), (-1.25, 1.25), (-.9, .95)], .6) for _ in range(24)]
    held = {f"{i:03}.png" for i in range(0, 96, 8)}
    m = cm.Model({1: cm.Camera(1, 1, W, H, np.array([F, F, W / 2, H / 2]))}, {
        i + 1: cm.Image(i + 1, Rotation.from_matrix(R.T).as_quat()[[3, 0, 1, 2]], -R.T @ o, 1, f"{i:03}.png")
        for i, (o, R) in enumerate(poses)}, {})
    planes = []
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        for s in (-1, 1):
            n, U = -s * np.eye(3)[ax], np.eye(3)[o[0]]
            V = np.cross(n, U)
            org = s * HALF[ax] * np.eye(3)[ax] - HALF[o[0]] * U - HALF[o[1]] * V
            planes.append(Plane(f"{ax}{s}", "wall", "r", n, float(n @ org), org, U, V, (2 * HALF[o[0]], 2 * HALF[o[1]])))

    def psnr(ply, views):
        e = [np.mean((np.clip(draw(ply, *c)[0], 0, 1) - np.clip(picture(*c), 0, 1)) ** 2) for c in views]
        return float(np.mean(-10 * np.log10(e)))
    prior = sw.PRIOR
    for name, behind, pr in (("as trained", None, prior), ("solid layer", .05, prior), ("solid layer", .08, prior),
                             ("photo colours", .05, 1e6)):
        p = t
        if behind:
            sw.PRIOR = pr
            p = plyio.concat([t, sw.solid_wall(t, planes, [q.id for q in planes], m, folder / "images", behind=behind,
                                               exclude_names=held)[0]])
        a = np.concatenate([draw(p, *c, wall_only=True)[1] for c in near])
        print(f"{name} {f'{behind * 100:.0f} cm' if behind else ''}: held-out {psnr(p, poses[::8]):.2f} dB, nearer "
              f"{psnr(p, near):.2f} dB, wall opacity {a.mean():.3f} (5th percentile {np.quantile(a, .05):.3f}), "
              f"under 0.95: {100 * (a < .95).mean():.1f}%", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "room":
        room(Path(sys.argv[2]), "--double" in sys.argv)
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]))
