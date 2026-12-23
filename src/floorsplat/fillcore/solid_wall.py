"""A closed layer of opaque discs behind the fitted walls, coloured with what shines through them (fill.wall_solid).

Why: a trained wall is often a few faint splats in front of other faint splats. From the filmed path the sum has the right
colour, but with two eyes or in motion you see into the wall. The normal backdrop (wall_backdrop.py) only closes places with less
than half coverage and carries photo colours; laid everywhere, photo colours change the picture, because the colour a
half-opaque wall needs behind it is not the colour of the wall. Here each disc gets the colour that completes the picture:

  photo = front + T * disc        front, T = colour and transmittance of the trained splats before the layer
  disc  = sum over views and pixels of T (photo - front) / sum of T^2     (least squares, one disc at a time)

Where T is near 0 the disc is hidden, and the mean photo colour is the prior (PRIOR). No training, CPU only.
Measured in experiments/solid_wall on made-up rooms only, so it is off by default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .. import plyio
from ..walls.noise import CARVE, CARVE_PAST, EDGE
from ..walls.planes import Plane

BEHIND = 0.05        # m behind the plane. Trained wall splats scatter by a few cm; closer discs hide some of them
SPACING = 0.05       # m
MAX_VIEWS = 120      # photos used, evenly over the section
MAX_SIDE = 320       # px, size the photos are compared at
PRIOR = 0.003        # weight of the mean photo colour, in units of T^2 per pixel: counts only where under about 5% shines through
MAX_R = 64           # px, largest splat radius drawn
PAIRS = 6_000_000    # splat-pixel pairs composited at once


class _Sheet:
    """Cells of the layer behind one plane. The grid reaches `behind` past the edges, so two walls meet at a corner."""

    def __init__(self, pl: Plane, others: list[Plane], behind: float, spacing: float):
        self.pl, self.s, self.behind = pl, spacing, behind
        self.pad = int(np.ceil(behind / spacing))
        self.nu, self.nv = (int(np.ceil(x / spacing)) + 2 * self.pad for x in pl.size)
        iv, iu = np.mgrid[:self.nv, :self.nu]
        uv = np.stack([(iu.ravel() - self.pad + 0.5) * spacing, (iv.ravel() - self.pad + 0.5) * spacing], 1)
        self.X = pl.point(uv[:, 0], uv[:, 1]) - behind * pl.n
        inner = pl.contains_uv(uv)
        # past the edge only where that is inside another wall (a corner), never out into a room
        rim = pl.contains_uv(uv, margin=self.pad * spacing) & ~inner
        back = np.zeros(len(uv), bool)
        for q in others:
            sd = q.signed_dist(self.X)
            near = q.contains_uv(q.uv(self.X), margin=self.pad * spacing)
            back |= near & (sd <= 0) & (sd >= -2 * behind - spacing)
            rim &= ~(near & (sd > 0) & (sd < 2 * behind + spacing))
        self.on = inner | (rim & back)
        for u0, u1, v0, v1 in pl.holes:
            self.on &= ~((uv[:, 0] > u0 - EDGE) & (uv[:, 0] < u1 + EDGE) & (uv[:, 1] > v0 - EDGE) & (uv[:, 1] < v1 + EDGE))

    def cell(self, X: np.ndarray) -> np.ndarray:
        """Cell index of points on the layer, -1 outside."""
        uv = np.floor(self.pl.uv(X) / self.s).astype(np.int64) + self.pad
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < self.nu) & (uv[:, 1] >= 0) & (uv[:, 1] < self.nv)
        return np.where(ok, uv[:, 1] * self.nu + uv[:, 0], -1)

    def carve(self, a: np.ndarray, b: np.ndarray) -> int:
        """Open the layer where a camera (a) saw a registered point (b) beyond it: niche, window, open door."""
        from scipy.spatial import cKDTree
        sa, sb = self.pl.signed_dist(a) + self.behind, self.pl.signed_dist(b) + self.behind
        far = np.abs(sb) / np.maximum(np.abs(sa) + np.abs(sb), 1e-9) * np.linalg.norm(b - a, axis=1) > CARVE_PAST
        hit = (sa > 0) & (sb < 0) & far
        if not hit.any() or not self.on.any():
            return 0
        Q = a[hit] + (sa[hit] / (sa[hit] - sb[hit]))[:, None] * (b[hit] - a[hit])
        i = np.flatnonzero(self.on)
        i = i[np.isfinite(cKDTree(Q).query(self.X[i], distance_upper_bound=CARVE)[0])]
        self.on[i] = False
        return len(i)


def _splat_arrays(ply: plyio.GaussianPly) -> dict:
    d = ply.data
    n = sum(k.startswith("f_rest_") for k in ply.names) // 3
    q = np.stack([d[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    M = plyio.quat_to_mat(q) * np.exp(np.stack([d[f"scale_{i}"] for i in range(3)], 1).astype(np.float64))[:, None, :]
    sh = np.stack([np.stack([d[f"f_dc_{c}"]] + [d[f"f_rest_{c * n + j}"] for j in range(n)], 1) for c in range(3)], 1)
    return {"P": ply.xyz.astype(np.float64), "M": M, "o": 1 / (1 + np.exp(-d["opacity"].astype(np.float64))), "sh": sh}


def front(s: dict, R: np.ndarray, C: np.ndarray, K, w: int, h: int, zmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Colour (h*w, 3) and transmittance (h*w) of the splats nearer than zmax (camera depth per pixel; 0 = pixel not needed)."""
    fx, fy, cx, cy = K
    X = (s["P"] - C) @ R.T
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy
    i = np.flatnonzero((z > 0.05) & (z < zmax.max(initial=0)) & (s["o"] > 1 / 255) & (u > -MAX_R) & (u < w + MAX_R)
                       & (v > -MAX_R) & (v < h + MAX_R))
    out, T = np.zeros((h * w, 3)), np.ones(h * w)
    i = i[np.argsort(z[i], kind="stable")]
    if not len(i):
        return out, T
    z, u, v, o = z[i], u[i], v[i], s["o"][i]
    J = np.zeros((len(i), 2, 3))
    J[:, 0, 0], J[:, 1, 1] = fx / z, fy / z
    J[:, 0, 2], J[:, 1, 2] = -fx * X[i, 0] / z ** 2, -fy * X[i, 1] / z ** 2
    A = (J @ R) @ s["M"][i]
    S = A @ A.transpose(0, 2, 1)
    a, b, c = S[:, 0, 0] + 0.3, S[:, 0, 1], S[:, 1, 1] + 0.3                      # 0.3 px^2: as Brush blurs
    det = np.maximum(a * c - b * b, 1e-12)
    r = np.sqrt(0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b * b, 0)))
    r = np.clip(np.ceil(np.sqrt(2 * np.log(255 * o)) * r), 1, MAX_R).astype(np.int64)
    D = s["P"][i] - C
    col = np.maximum(plyio.eval_sh(s["sh"][i].astype(np.float64), D / np.linalg.norm(D, axis=1, keepdims=True)) + 0.5, 0)
    cost = np.cumsum((2 * r + 1) ** 2)
    cuts = np.unique(np.r_[0, np.searchsorted(cost, np.arange(PAIRS, cost[-1], PAIRS)), len(i)])
    for j0, j1 in zip(cuts[:-1], cuts[1:]):
        g, px, al = [], [], []
        for rr in np.unique(r[j0:j1]):
            k = j0 + np.flatnonzero(r[j0:j1] == rr)
            oy, ox = (m.ravel() for m in np.mgrid[-rr:rr + 1, -rr:rr + 1])
            x = np.floor(u[k]).astype(np.int64)[:, None] + ox
            y = np.floor(v[k]).astype(np.int64)[:, None] + oy
            du, dv = x + 0.5 - u[k, None], y + 0.5 - v[k, None]
            t = o[k, None] * np.exp(-0.5 * (c[k, None] * du * du - 2 * b[k, None] * du * dv + a[k, None] * dv * dv) / det[k, None])
            m = (t > 1 / 255) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            p = np.where(m, y * w + x, 0)
            m &= (z[k, None] < zmax[p]) & (T[p] > 1e-4)
            px.append(p[m])
            al.append(np.minimum(t[m], 0.999))
            g.append(np.broadcast_to(k[:, None], m.shape)[m])
        px, al, g = np.concatenate(px), np.concatenate(al), np.concatenate(g)
        if not len(px):
            continue
        q = np.lexsort((g, px))                                                  # g is in depth order
        px, al, g = px[q], al[q], g[q]
        lt = np.log1p(-al)
        cs = np.cumsum(lt)
        f = np.searchsorted(px, px, side="left")
        wt = T[px] * np.exp(cs - lt - np.where(f > 0, cs[np.maximum(f - 1, 0)], 0)) * al
        for ch in range(3):
            out[:, ch] += np.bincount(px, wt * col[g, ch], h * w)
        T *= np.exp(np.bincount(px, lt, h * w))
    return out, T


def solid_wall(train: plyio.GaussianPly, planes: list[Plane], use_ids, model, image_dir, *, behind: float = BEHIND,
               spacing: float = SPACING, max_views: int = MAX_VIEWS, max_side: int = MAX_SIDE,
               exclude_names: set[str] | None = None,
               log: Callable = lambda m: None) -> tuple[plyio.GaussianPly, dict]:
    """Discs behind the planes use_ids (metric model coordinates), as a PLY with the properties of train, and a record.
    exclude_names: photos whose colours are not used (held-out images). Cells no photo looks at stay empty."""
    import cv2

    from ..colmap.runner import check_cancel
    from ..walls.facetex import _imread
    from ..walls.seed import camera_intrinsics
    from .wall_backdrop import to_disc_splats

    use = set(use_ids)
    used = [p for p in planes if p.id in use]
    sheets = [_Sheet(p, [q for q in planes if q.id != p.id], behind, spacing) for p in used]
    info: dict = {"mode": "solid", "behind_m": behind, "spacing_m": spacing, "planes_used": [p.id for p in used]}
    cams = {i: im.center for i, im in model.images.items()}
    sight = [(cams[int(t[0])], p.xyz) for p in model.points.values() for t in p.track if int(t[0]) in cams]
    if sight:
        a, b = (np.array(x, float) for x in zip(*sight))
        info["carved"] = sum(s.carve(a, b) for s in sheets)
    start = np.cumsum([0] + [len(s.on) for s in sheets])
    N = int(start[-1])
    num, den, photo, seen = np.zeros((N, 3)), np.zeros(N), np.zeros((N, 3)), np.zeros(N)
    ims = sorted((im for im in model.images.values() if im.name not in (exclude_names or ())), key=lambda im: im.name)
    if len(ims) > max_views:
        ims = [ims[k] for k in np.linspace(0, len(ims) - 1, max_views).round().astype(int)]
    arr = _splat_arrays(train)
    used_views = 0
    for im in ims:
        check_cancel()
        img = _imread(Path(image_dir) / im.name, cv2.IMREAD_COLOR)
        if img is None:
            continue
        cam = model.cameras[im.camera_id]
        k = min(1.0, max_side / max(img.shape[:2]))
        w, h = max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].reshape(-1, 3) / 255.0
        fx, fy, cx, cy = camera_intrinsics(cam)
        sx, sy = w / cam.width, h / cam.height
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        C = np.asarray(im.center, float)
        y, x = np.mgrid[:h, :w]
        ray = np.stack([(x.ravel() + 0.5 - cx) / fx, (y.ravel() + 0.5 - cy) / fy, np.ones(w * h)], 1) @ im.R   # depth 1
        depth, cell = np.full(w * h, np.inf), np.full(w * h, -1)
        for j, s in enumerate(sheets):
            d0, dn = s.pl.signed_dist(C) + behind, ray @ s.pl.n
            if d0 <= 0:
                continue
            with np.errstate(divide="ignore"):
                t = np.where(dn < -1e-6, -d0 / dn, np.inf)
            q = np.flatnonzero(t < depth)
            c = s.cell(C + t[q, None] * ray[q])
            ok = (c >= 0) & s.on[c]
            depth[q[ok]], cell[q[ok]] = t[q[ok]], c[ok] + start[j]
        hit = cell >= 0
        if not hit.any():
            continue
        col, T = front(arr, im.R, C, (fx, fy, cx, cy), w, h, np.where(hit, depth, 0))
        c, T = cell[hit], T[hit]
        res = T[:, None] * (img[hit] - col[hit])
        for ch in range(3):
            num[:, ch] += np.bincount(c, res[:, ch], N)
            photo[:, ch] += np.bincount(c, img[hit][:, ch], N)
        den += np.bincount(c, T * T, N)
        seen += np.bincount(c, minlength=N)
        used_views += 1
    ok = seen > 0
    n = np.maximum(seen, 1)[:, None]                           # per pixel, so PRIOR does not depend on the number of views
    rgb = np.clip((num / n + PRIOR * photo / n) / (den[:, None] / n + PRIOR), 0, 1)
    parts = [(s, slice(a, b)) for s, a, b in zip(sheets, start[:-1], start[1:])]
    if ok.any():
        out = to_disc_splats(np.concatenate([s.X[ok[r]] for s, r in parts]),
                             *(np.concatenate([np.tile(v(s.pl), (int(ok[r].sum()), 1)) for s, r in parts])
                               for v in (lambda p: p.n, lambda p: p.U, lambda p: np.cross(p.n, p.U))),
                             rgb[ok], spacing, train.names)
    else:
        out = plyio.make(0, train.names)
    info.update(added=int(out.n), views=used_views,
                shines_through=round(float(np.sqrt(den[ok] / seen[ok]).mean()), 4) if ok.any() else None)
    log(f"solid layer behind {len(used)} fitted planes: {out.n:,} discs, colours from {used_views} photos "
        f"(on average {info['shines_through'] or 0:.0%} of them shows through the wall)")
    return out, info
