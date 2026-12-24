"""Is a registered section bent? Judged from the straight edges in its images, without any reference.

A section can come out bent or torn although every image registered with a small error: one weak spot (a fast turn, a
glass door) and everything after it is turned. Neither side can tell. But door frames and wall corners are vertical, so with
the right poses the vertical of the building has the same direction in every image. In a bent section it moves
(ADVIO, experiments/bent_section).

1 segments   straight edges of each image (OpenCV LSD, ends undistorted). An edge and the camera centre span a plane; in world
             coordinates every vertical edge's plane contains the vertical
2 votes      share of the edge length that agrees with each direction up to MAX_TILT deg around the section's up, over
             neighbouring images
3 path       the vertical of every image: most votes, minus a price per degree of change (Viterbi). A single misjudged
             stretch (looking down along a corridor, the floor edges point to the same place) is cheaper to skip
bend_deg = largest angle between two images of that path. It sees bends about level axes only, not a pure turn about the vertical.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import pair_verify
from .model import Camera, Model

BENT_DEG = 4.5           # from here a section is called bent (straight sections of a flat read up to 3.0, once 4.1)
MAX_TILT = 24            # deg, grid of verticals looked at (1 deg steps)
CONE = 30.0              # deg: an edge plane further from the section's up says nothing about the vertical
WIDTH = 1.0              # deg: an edge this far off counts a quarter
PRICE = 0.002            # votes x images per degree of change: a turn of 10 deg must hold for a few % of the section
MIN_LEN = 0.03           # of the longer image side: shorter segments are texture
MAX_SIDE = 960           # px the edges are looked for at
NEAR = 2                 # images each side that vote together
MIN_IMAGES = 20
MAX_IMAGES = 600         # evenly thinned above this (time)
MIN_SUPPORT = 0.1        # median share of edge length behind the path; less = no vertical edges to judge by


def edge_planes(gray: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (camera axes) of the planes through the straight edges, and the edge lengths / longer image side."""
    side = max(gray.shape)
    sc = min(1.0, MAX_SIDE / side)
    if sc < 1:
        gray = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    seg = cv2.createLineSegmentDetector().detect(gray)[0]
    seg = np.zeros((0, 4)) if seg is None else np.asarray(seg, float).reshape(-1, 4) / sc
    ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) / side
    seg, ln = seg[ln > MIN_LEN], ln[ln > MIN_LEN]
    if not len(seg):
        return np.zeros((0, 3)), ln
    K, dist = pair_verify.camera_to_cv(cam)
    x = cv2.undistortPoints(seg.reshape(-1, 1, 2), K, dist).reshape(-1, 2, 2)
    x = np.concatenate([x, np.ones((len(x), 2, 1))], 2)
    n = np.cross(x[:, 0], x[:, 1])
    return n / np.linalg.norm(n, axis=1, keepdims=True), ln


def _grid() -> np.ndarray:
    t = np.tan(np.radians(np.arange(-MAX_TILT, MAX_TILT + 1.0)))
    g = np.array([[a, b, 1.0] for a in t for b in t])
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def _votes(edges: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """edges = per image (plane normals in levelled world axes, lengths) -> (images, grid, grid) share of the length."""
    G = _grid()
    S, L = np.zeros((len(edges), len(G))), np.zeros(len(edges))
    for i, (n, ln) in enumerate(edges):
        k = np.abs(n[:, 2]) < np.sin(np.radians(CONE))
        if k.any():
            off = np.degrees(np.abs(n[k] @ G.T))
            S[i], L[i] = (ln[k][:, None] / (1 + (off / WIDTH) ** 2) ** 2).sum(0), ln[k].sum()
    i = np.arange(len(edges))
    a, b = np.maximum(i - NEAR, 0), np.minimum(i + NEAR + 1, len(edges))
    cs, cl = np.vstack([np.zeros(len(G)), np.cumsum(S, 0)]), np.r_[0, np.cumsum(L)]
    side = 2 * MAX_TILT + 1
    return ((cs[b] - cs[a]) / np.maximum(cl[b] - cl[a], 0.5)[:, None]).reshape(-1, side, side)


def _spread(g: np.ndarray, price: float) -> np.ndarray:
    """max over all directions of g minus price per degree (both axes): distance transform, two passes per axis."""
    for ax in (0, 1):
        x = np.arange(g.shape[ax]) * price
        x = x[:, None] if ax == 0 else x[None]
        g = np.maximum(np.maximum.accumulate(g + x, ax) - x,
                       np.flip(np.maximum.accumulate(np.flip(g - x, ax), ax), ax) + x)
    return g


def _path(U: np.ndarray) -> np.ndarray:
    """(images, 2) grid indices with the most votes in total, minus the price of every change."""
    price = PRICE * len(U)
    best = [U[0]]
    for u in U[1:]:
        best.append(_spread(best[-1], price) + u)
    X, Y = np.indices(U.shape[1:])
    p = np.unravel_index(best[-1].argmax(), X.shape)
    out = [p]
    for b in best[-2::-1]:
        q = b - price * (abs(X - p[0]) + abs(Y - p[1]))
        q[p] += 1e-9                                         # equal: stay
        p = np.unravel_index(q.argmax(), X.shape)
        out.append(p)
    return np.array(out[::-1])


def judge(names: list[str], edges: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """{"bend_deg", "bent", "support", "at": image where the vertical changes most} or {"skipped": why}."""
    if len(names) < MIN_IMAGES:
        return {"skipped": f"{len(names)} images"}
    U = _votes(edges)
    p = _path(U)
    sup = float(np.median(U[np.arange(len(U)), p[:, 0], p[:, 1]]))
    if sup < MIN_SUPPORT:
        return {"skipped": "too few vertical edges", "support": round(sup, 3)}
    v = _grid().reshape(*U.shape[1:], 3)[p[:, 0], p[:, 1]]
    far = np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
    i, j = sorted(np.unravel_index(far.argmax(), far.shape))
    out = {"bend_deg": round(float(far[i, j]), 1), "bent": bool(far[i, j] >= BENT_DEG), "support": round(sup, 3)}
    if out["bend_deg"] > 0:
        # middle of the change: first image nearer to the later direction
        k = next(k for k in range(i, j + 1) if far[k, j] <= far[k, i])
        out["at"] = names[k]
    return out


def check(m: Model, images: Path) -> dict:
    """judge() of a registered model and the folder with its images."""
    ims = sorted((im for im in m.images.values() if len(im.pid) == 0 or (im.pid >= 0).any()), key=lambda im: im.name)
    if len(ims) < MIN_IMAGES:
        return {"skipped": f"{len(ims)} images"}
    if len(ims) > MAX_IMAGES:
        ims = [ims[i] for i in np.linspace(0, len(ims) - 1, MAX_IMAGES).astype(int)]
    R = np.array([im.R.T for im in ims])
    Q = pair_verify.level_rotation(R, np.array([im.center for im in ims]))
    names, edges = [], []
    for im, r in zip(ims, Q @ R):
        try:
            g = cv2.imdecode(np.fromfile(images / im.name, np.uint8), cv2.IMREAD_GRAYSCALE)
        except (OSError, cv2.error):
            g = None
        if g is None:
            continue
        n, ln = edge_planes(g, m.cameras[im.camera_id])
        names.append(im.name)
        edges.append((n @ r.T, ln))
    return judge(names, edges)
