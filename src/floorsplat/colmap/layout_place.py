"""Where in the building does a section belong? Candidate placements from its own local floor plan, without matching
images (used by auto_place when image matching attached a section to nothing).

A room video starts and often ends in the corridor in front of its door, so the room's model also holds a piece of
that corridor: wall, door gap and the space that was walked. Each section becomes a small top-view map from its own
points and cameras (wall / seen empty / unknown), and the section is slid over the map of everything placed so far.

  good   its walls lie on walls of the building
  bad    its walls stand where the building was seen empty, or it saw empty space (or walked) where there is a wall
  0      where either of the two saw nothing

All shifts are scored at once by FFT, for every rotation that lines the walls up (4 for right-angled buildings) and
a range of scales (each section's scale is a camera-height guess). The result is a short list, not a decision: rooms
look alike from above. auto_place tries each candidate as the start of the image alignment, which confirms or
rejects it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import model as cmodel

CELL = 0.10                 # m
WALL_Z = (0.3, 2.2)         # heights above the floor that make walls (m); the floor and most ceilings stay out
Z_BIN = 0.3                 # a wall has points at several heights
MAX_VIEW = 8.0              # points farther than this from the camera that saw them are not used (m)
RAY_STOP = 0.25             # seen empty up to this far before the point (m)
MAX_RAYS = 150_000
SCALES = (0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.25)
SCALE_SIGMA = 0.12          # camera-height scales are usually within this of each other (ratio)
WIDE_SCALES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.40)
WIDE_SIGMA = 0.25           # second search, for a section whose size guess is far off
YAW_FINE = (-4.0, -2.0, 0.0, 2.0, 4.0)      # around each wall direction (deg)
CONFLICT = 0.5              # weight of a contradicted cell against a matched wall cell
WALKED = 4.0                # a camera position counts as this many seen-empty cells
MIN_MATCH_M = 2.5           # a candidate needs this much matched wall (m)
SAME_M, SAME_DEG = 1.0, 15.0    # candidates closer than this are one


@dataclass
class Cells:
    """Top-view evidence of one or more sections, as weighted 2D points (metres, z-up frame of the section)."""
    wall: np.ndarray        # (N, 2)
    wall_w: np.ndarray      # (N,) 0..1
    empty: np.ndarray       # (M, 2) cells seen through
    path: np.ndarray        # (K, 2) camera positions
    yaw: float | None       # wall direction mod 90 deg, None if there is no clear one


def join(parts: list[Cells]) -> Cells:
    yaw = next((p.yaw for p in parts if p.yaw is not None), None)
    return Cells(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("wall", "wall_w", "empty", "path")), yaw)


def _unique_cells(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points -> (cell index (N, 2) of each cell, cell number of each point, count per cell)."""
    c, inv, n = np.unique(np.floor(P / CELL).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    return c, inv.ravel(), n


def cells(m: cmodel.Model, F: np.ndarray, min_track: int = 3) -> Cells:
    """Section model + its level metric frame F (floor z = 0) -> top-view evidence, in frame F."""
    F = np.asarray(F, float)
    ims = list(m.images.values())
    row = {im.id: i for i, im in enumerate(ims)}
    C = np.array([im.center for im in ims]).reshape(-1, 3) @ F[:3, :3].T + F[:3, 3]
    pts = [p for p in m.points.values() if len(p.track) >= min_track]
    X = np.array([p.xyz for p in pts]).reshape(-1, 3) @ F[:3, :3].T + F[:3, 3]
    pi = np.repeat(np.arange(len(pts)), [len(p.track) for p in pts]) if pts else np.zeros(0, int)
    ci = np.array([row.get(int(t[0]), -1) for p in pts for t in p.track], int)
    ok = ci >= 0
    pi, ci = pi[ok], ci[ok]
    near = np.linalg.norm(X[pi, :2] - C[ci, :2], axis=1) < MAX_VIEW
    pi, ci = pi[near], ci[near]
    seen = np.zeros(len(X), bool)
    seen[pi] = True

    # seen empty: along the rays from the cameras (any height: a full-height wall lets no ray through)
    if len(pi) > MAX_RAYS:
        k = np.random.default_rng(0).choice(len(pi), MAX_RAYS, replace=False)
        pi, ci = pi[k], ci[k]
    a, b = C[ci, :2], X[pi, :2]
    L = np.linalg.norm(b - a, axis=1)
    n = np.maximum(0, np.floor((L - RAY_STOP) / CELL)).astype(int)
    j = np.repeat(np.arange(len(n)), n)
    step = (np.arange(len(j)) - np.repeat(np.cumsum(n) - n, n) + 0.5) * CELL
    R = a[j] + (b - a)[j] * (step / np.maximum(L[j], 1e-9))[:, None]
    ec, _, en = _unique_cells(R) if len(R) else (np.zeros((0, 2), np.int64), None, np.zeros(0, int))

    # walls: cells with points at several heights that few rays pass
    W = X[seen & (X[:, 2] > WALL_Z[0]) & (X[:, 2] < WALL_Z[1])]
    if len(W):
        wc, inv, wn = _unique_cells(W[:, :2])
        zb = np.floor((W[:, 2] - WALL_Z[0]) / Z_BIN).astype(np.int64)
        bins = np.bincount(np.unique(inv * 64 + zb) // 64, minlength=len(wc))
        rays = dict(zip(map(tuple, ec.tolist()), en.tolist()))
        through = np.array([rays.get(tuple(c), 0) for c in wc.tolist()])
        keep = (bins >= 2) & (through <= 3 * wn)
        wc, w = wc[keep], np.minimum(1.0, bins[keep] / 4.0)
    else:
        wc, w = np.zeros((0, 2), np.int64), np.zeros(0)
    solid = set(map(tuple, wc.tolist()))
    free = np.array([n_ >= 2 and tuple(c) not in solid for c, n_ in zip(ec.tolist(), en)], bool)
    return Cells((wc + 0.5) * CELL, w, (ec[free] + 0.5) * CELL if len(ec) else np.zeros((0, 2)), C[:, :2],
                 wall_yaw(wc))


def wall_yaw(wc: np.ndarray, min_gain: float = 1.25) -> float | None:
    """Direction (deg, 0-90) in which the wall cells line up: the rotation with the sharpest x and y histograms."""
    if len(wc) < 30:
        return None
    P = (wc - wc.mean(0)) * CELL
    yaws = np.arange(0, 90, 1.0)
    s = np.zeros(len(yaws))
    for i, y in enumerate(np.radians(yaws)):
        c, d = math.cos(y), math.sin(y)
        for v in (P[:, 0] * c + P[:, 1] * d, -P[:, 0] * d + P[:, 1] * c):
            h = np.bincount(np.floor((v - v.min()) / CELL).astype(int)).astype(float)
            s[i] += (h ** 2).sum()
    k = int(np.argmax(s))
    return float(yaws[k]) if s[k] > min_gain * np.median(s) else None


def _raster(P, w, lo, shape, blur=0, cap=1.0):
    ij = np.floor((P - lo) / CELL).astype(int)
    ok = ((ij >= 0) & (ij < shape)).all(1)
    g = np.zeros(shape)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), np.broadcast_to(w, len(P))[ok])
    g = np.minimum(g, cap)
    for _ in range(blur):
        g = np.maximum.reduce([g, *(0.7 * np.roll(g, d, a) for a in (0, 1) for d in (1, -1))])
    return g


def _shrink(E):
    """Empty cells whose 4 neighbours are empty too (edges are uncertain by a cell or two)."""
    return np.minimum.reduce([E, *(np.roll(E, d, a) for a in (0, 1) for d in (1, -1))])


def _sim(yaw_deg: float, s: float, t, pivot) -> np.ndarray:
    c, d = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.diag([s, s, s, 1.0])
    M[:2, :2] = s * np.array([[c, -d], [d, c]])
    M[:2, 3] = np.asarray(t) + pivot - M[:2, :2] @ pivot
    return M


def candidates(ref: Cells, sec: Cells, top: int = 5, scales=SCALES, sigma: float = SCALE_SIGMA) -> list[dict]:
    """[{"M": 4x4 (section frame -> building), "score", "matched_m", "conflict", "yaw_deg", "scale"}], best first.
    score = matched wall cells - contradicted cells; conflict = contradicted / matched."""
    from scipy import fft
    if len(ref.wall) < 20 or len(sec.wall) < 20:
        return []
    pivot = np.concatenate([sec.wall, sec.path]).mean(0)
    allB = np.concatenate([sec.wall, sec.empty, sec.path]) - pivot
    rB = float(np.linalg.norm(allB, axis=1).max()) * max(scales) + 2 * CELL
    allA = np.concatenate([ref.wall, ref.empty, ref.path])
    lo = allA.min(0) - rB
    shape = tuple(fft.next_fast_len(int(v), real=True) for v in np.ceil((allA.max(0) + rB - lo) / CELL) + 1)
    mid = (np.array(shape) // 2 + 0.5) * CELL               # pivot is put here in the section's raster
    WA = _raster(ref.wall, ref.wall_w, lo, shape, blur=2)
    solidA = _raster(ref.wall, ref.wall_w, lo, shape)
    EA = _raster(ref.empty, 1.0, lo, shape)
    EA[_raster(ref.path, 1.0, lo, shape) > 0] = 1
    EA = _shrink(EA) * (WA <= 0)
    fA = [fft.rfft2(g, workers=2) for g in (WA - CONFLICT * EA, solidA, WA)]
    if ref.yaw is not None and sec.yaw is not None:
        yaws = [(ref.yaw - sec.yaw + 90 * k + d) for k in range(4) for d in YAW_FINE]
    else:
        yaws = list(np.arange(0, 360, 4.0))
    found = []
    for s in scales:
        prior = math.exp(-0.5 * (math.log(s) / sigma) ** 2)
        for y in yaws:
            A = _sim(y, s, (0, 0), np.zeros(2))[:2, :2]
            put = lambda P: (P - pivot) @ A.T + mid         # noqa: E731,B023
            WB = _raster(put(sec.wall), sec.wall_w, 0, shape)
            EB = _shrink(_raster(put(sec.empty), 1.0, 0, shape, blur=1) > 0.5) * 1.0
            PB = _raster(put(sec.path), WALKED, 0, shape, cap=WALKED)
            EB = np.maximum(EB * (WB <= 0), PB)
            fW, fE = np.conj(fft.rfft2(WB, workers=2)), np.conj(fft.rfft2(EB, workers=2))
            S = fft.irfft2(fA[0] * fW - CONFLICT * fA[1] * fE, s=shape, workers=2)
            Q = fft.irfft2(fA[2] * fW, s=shape, workers=2)
            S /= s                                          # a larger section covers more cells
            for _ in range(top):
                i = np.unravel_index(int(np.argmax(S)), shape)
                sc = float(S[i]) * prior
                if sc <= 0:
                    break
                d = np.array([v if v <= n // 2 else v - n for v, n in zip(i, shape)]) * CELL
                M = _sim(y, s, lo + mid + d - pivot, pivot)
                hit = float(Q[i]) / s
                found.append({"M": M, "score": sc, "matched_m": hit * CELL, "conflict": max(0.0, hit - float(S[i])) / max(hit, 1e-9),
                              "yaw_deg": y % 360, "scale": s, "_at": M[:2, :2] @ pivot + M[:2, 3]})
                k = int(round(SAME_M / CELL))
                S[np.ix_(np.arange(i[0] - k, i[0] + k + 1) % shape[0], np.arange(i[1] - k, i[1] + k + 1) % shape[1])] = -np.inf
    out: list[dict] = []
    for f in sorted(found, key=lambda f: -f["score"]):
        if f["matched_m"] < MIN_MATCH_M:
            continue
        if all(np.linalg.norm(f["_at"] - o["_at"]) > SAME_M or
               abs((f["yaw_deg"] - o["yaw_deg"] + 180) % 360 - 180) > SAME_DEG for o in out):
            out.append(f)
            if len(out) == top:
                break
    for f in out:
        del f["_at"]
    return out
