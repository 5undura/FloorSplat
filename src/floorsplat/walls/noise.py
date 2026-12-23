"""Opaque splats of random colour just behind the walls, floor and ceiling, present only during training.

Why: training compares only final colours. A wall made of a few faint layers in front of fog gives the right colour
from the filmed path, so nothing makes it opaque, and it looks see-through from anywhere else. With changing random
colours right behind it, whatever shines through is wrong, and the trainer has to make the wall itself opaque. The
idea is Noise Guided Splatting (https://arxiv.org/abs/2510.15736), which fills the inside of objects; here the cameras
are inside, so the noise goes on the far side of the fitted planes. Written from the paper's idea, no code taken.

It must not hide anything a camera really saw: door holes stay open, and noise crossed by a line from a camera to a
registered point beyond it is removed (carve: niches, windows, glass doors, a plane fitted too far forward).
"""
from __future__ import annotations

import numpy as np

from .. import plyio
from ..colmap import model as cmodel
from .planes import Plane
from .seed import sample_faces

DEPTHS = (0.06, 0.09)       # m behind the plane, one layer each (beyond the on-plane band of vrview, 0.05)
SPACING = 0.05              # m between discs
SIGMA = 0.05                # m, disc radius (1 sigma): neighbours overlap into a closed sheet
THICK = 0.002               # m
LOGIT = 15.0                # opacity, so high that a few hundred steps cannot open it
CARVE = 0.15                # m around a sight line that passes through the noise
CARVE_PAST = 0.10           # m the registered point must lie beyond the noise
EDGE = 0.15                 # m kept free around door holes (seen at an angle, the noise would stand in the opening)


def positions(planes: list[Plane], model: cmodel.Model, rng=0, max_rays: int = 2_000_000) -> tuple[np.ndarray, np.ndarray, dict]:
    """Disc centres (N, 3), their normals and a record. Planes and model in the same metric coordinates."""
    from scipy.spatial import cKDTree
    X0, face = sample_faces(planes, SPACING, rng, jitter=0.2)
    if not len(X0):
        return np.zeros((0, 3)), np.zeros((0, 3)), {"placed": 0, "carved": 0}
    keep = np.ones(len(X0), bool)
    for k, p in enumerate(planes):
        i = np.flatnonzero(face == k)
        uv = p.uv(X0[i])
        for u0, u1, v0, v1 in p.holes:
            keep[i] &= ~((uv[:, 0] > u0 - EDGE) & (uv[:, 0] < u1 + EDGE) & (uv[:, 1] > v0 - EDGE) & (uv[:, 1] < v1 + EDGE))
    X0, face = X0[keep], face[keep]
    cams = {i: im.center for i, im in model.images.items()}
    a, b = [], []
    for p in model.points.values():
        for t in p.track:
            c = cams.get(int(t[0]))
            if c is not None:
                a.append(c)
                b.append(p.xyz)
    a, b = np.array(a, float).reshape(-1, 3), np.array(b, float).reshape(-1, 3)
    if len(a) > max_rays:
        j = np.random.default_rng(rng).choice(len(a), max_rays, replace=False)
        a, b = a[j], b[j]
    P, N, placed = [], [], 0
    for k, p in enumerate(planes):
        for depth in DEPTHS:
            X = X0[face == k] - depth * p.n
            placed += len(X)
            sa, sb = a @ p.n - p.d + depth, b @ p.n - p.d + depth         # signed distance to this noise layer
            L = np.linalg.norm(b - a, axis=1)
            hit = (sa * sb < 0) & (np.abs(sb) / np.maximum(np.abs(sa) + np.abs(sb), 1e-9) * L > CARVE_PAST)
            if hit.any() and len(X):
                f = (sa[hit] / (sa[hit] - sb[hit]))[:, None]
                Q = a[hit] + f * (b[hit] - a[hit])
                X = X[~np.isfinite(cKDTree(Q).query(X, distance_upper_bound=CARVE)[0])]
            P.append(X)
            N.append(np.broadcast_to(p.n, X.shape))
    P, N = np.concatenate(P), np.concatenate(N)
    return P, N, {"placed": placed, "carved": placed - len(P)}


def splats(P: np.ndarray, N: np.ndarray, names: list[str], rng=0) -> plyio.GaussianPly:
    """Opaque discs at P facing N, random colours, with the attributes `names` (of the PLY they are added to)."""
    out = plyio.make(len(P), list(names))
    d = out.data
    for i, k in enumerate("xyz"):
        d[k] = P[:, i]
    n = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    t = np.where(np.abs(n[:, [0]]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(n, t)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    q = plyio.mat_to_quat(np.stack([u, np.cross(n, u), n], axis=2)) if len(P) else np.zeros((0, 4))
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    d["scale_0"] = d["scale_1"] = np.log(SIGMA)
    d["scale_2"] = np.log(THICK)
    d["opacity"] = LOGIT
    recolour(d, rng)
    return out


def recolour(d: np.ndarray, rng) -> None:
    """New saturated random colours (each channel 0 or 1, never black or white: walls and shadows often are)."""
    rng = np.random.default_rng(rng)
    c = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]], float)[rng.integers(0, 6, len(d))]
    for i in range(3):
        d[f"f_dc_{i}"] = (c[:, i] - 0.5) / plyio.SH_C0


def strip(trained: plyio.GaussianPly, n_real: int, noise: plyio.GaussianPly, tol: float) -> plyio.GaussianPly:
    """The first n_real rows of a trained [scene + noise] PLY. Raises if the trainer changed the row count or order."""
    if trained.n != n_real + noise.n:
        raise ValueError(f"the trainer returned {trained.n} splats for {n_real} + {noise.n}: it pruned or added some")
    moved = np.linalg.norm(trained.xyz[n_real:] - noise.xyz, axis=1)
    if noise.n and np.quantile(moved, 0.99) > tol:
        raise ValueError("the last rows are not the noise splats any more: the trainer reordered the PLY")
    return plyio.GaussianPly(trained.data[:n_real].copy(), list(trained.comments))
