"""2D floor map for robots from the building splats: an occupancy grid that ROS 2 Nav2 (map_server) loads.

Occupied = something blocks the view between LOW and the robot's height, free = floor seen, nothing above it and
reachable from where the camera walked, everything else = unknown. Coordinates are those of building.ply (z up, metres).

"Blocks" is accumulated optical depth, not splat count or an opacity limit: most splats here are semi-transparent
(over 80%), and a wall is the sum of many of them. Each splat is spread over its two longer axes, because floors and
walls are often a few large splats whose centres alone leave the map full of holes.
One flat floor is assumed (no stairs or ramps).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import plyio
from .fsutil import replace_retry

FREE, OCCUPIED, UNKNOWN = 254, 0, 205       # grey values Nav2's own map_saver writes
LOW = 0.15              # splats lower than this above the floor belong to the floor (m)
SLICE = 0.10            # height of one layer of the obstacle grid (m)
FLOOR_BAND = 0.10       # floor surface = splats within this of the floor height (m)
BLOCK_TAU = 0.7         # optical depth that makes a cell occupied: half of the light stopped (-ln 0.5)
FLOOR_TAU = 0.3         # ... and that counts as seen floor
MAX_TAU = 3.0           # one splat counts at most this much (95% opaque), so a tiny solid dot is not a wall
CLOSE_GAP = 0.15        # holes in the seen floor up to about twice this are filled (m)
WALKED = 0.20           # the person filming fitted through: this radius around each camera is kept clear (m)
REACH = 15.0            # splats farther than this from every camera (bounding box) are ignored (m)
MAX_CELLS = 40_000_000
_STEPS = np.array([1, 2, 3, 5, 8, 12, 18, 27, 41])      # samples along one splat axis


@dataclass
class NavMap:
    grid: np.ndarray            # (H, W) uint8 image, first row = highest y
    origin: tuple[float, float]  # lower-left corner (x, y) of the image, m
    cell: float
    stats: dict


def _splats(rows: np.ndarray) -> tuple[np.ndarray, ...]:
    """-> centre (N,3), the two longer half axes at 1 sigma (N,3) each, |vertical part of the normal|, tau * area."""
    rows = rows[plyio.finite_rows(rows)]
    P = np.stack([rows[k] for k in "xyz"], 1).astype(np.float64)
    s = np.exp(np.clip(np.stack([rows[f"scale_{i}"] for i in range(3)], 1).astype(np.float64), -20, 5))
    R = plyio.quat_to_mat(np.stack([rows[f"rot_{i}"] for i in range(4)], 1).astype(np.float64))
    order = np.argsort(-s, axis=1)
    i = np.arange(len(P))
    a = R[i, :, order[:, 0]] * s[i, order[:, 0]][:, None]
    b = R[i, :, order[:, 1]] * s[i, order[:, 1]][:, None]
    nz = np.abs(R[i, 2, order[:, 2]])
    tau = np.minimum(np.logaddexp(0, rows["opacity"].astype(np.float64)), MAX_TAU)      # -ln(1 - sigmoid(logit))
    return P, a, b, nz, tau * 2 * np.pi * s[i, order[:, 0]] * s[i, order[:, 1]]


def _blocks(ply, rows: int = 1 << 18):
    if isinstance(ply, plyio.GaussianPly):
        for k in range(0, ply.n, rows):
            yield ply.data[k:k + rows]
    else:
        for _, d in plyio._read_blocks(ply, plyio.read_header(ply), rows):
            yield d


def floor_height(ply, cams: np.ndarray) -> float:
    """Height of the floor the camera was carried over: looking down on the walked path, the level where horizontal
    surfaces stop half of the light, middle value over the path. The level with the most splats, used before, can be a
    hidden layer under the floor (InteriorGS 12-23: 13-15 cm low in two of three scenes, so the floor became an obstacle).
    A path cell with no such surface does not count; when under a fifth have one, the level with the most is used."""
    top, dz, cell = float(np.median(cams[:, 2])), 0.02, 0.1
    n = int(round(2.0 / dz))                                  # 0.5 to 2.5 m below the camera, highest level first
    lo = np.floor(cams[:, :2].min(0) / cell) - 1
    size = (np.floor(cams[:, :2].max(0) / cell) - lo + 2).astype(int)
    index = np.full(size, -1)
    c = np.unique((np.floor(cams[:, :2] / cell) - lo).astype(int), axis=0)
    index[c[:, 0], c[:, 1]] = np.arange(len(c))
    vol = np.zeros((len(c), n))
    for d in _blocks(ply):
        P, a, b, nz, w = _splats(d)
        r = 1.5 * np.sqrt(a ** 2 + b ** 2)[:, :2]
        m = ((nz > 0.8) & (P[:, 2] > top - 2.5) & (P[:, 2] < top - 0.5) & (w > 1e-7)
             & (P[:, :2] + r > lo * cell).all(1) & (P[:, :2] - r < (lo + size) * cell).all(1))
        # height of the splat's centre: a tilted end must not count as a surface above the floor
        flat = [np.where([True, True, False], v[m], 0.0) for v in (a, b)]
        for Q, q in _spread(P[m], *flat, w[m] / cell ** 2, cell):
            ij = (np.floor(Q[:, :2] / cell) - lo).astype(int)
            ok = ((ij >= 0) & (ij < size)).all(1)
            k = np.full(len(Q), -1)
            k[ok] = index[ij[ok, 0], ij[ok, 1]]
            ok = k >= 0
            np.add.at(vol, (k[ok], np.minimum(((top - 0.5 - Q[ok, 2]) / dz).astype(int), n - 1)), q[ok])
    if not vol.any():
        raise ValueError("no floor found under the camera path, so there is no height to cut the map at")
    tau = np.cumsum(vol, 1)
    hit = tau[:, -1] >= BLOCK_TAU
    if hit.mean() >= 0.2:
        k = float(np.median(np.argmax(tau[hit] >= BLOCK_TAU, axis=1)))
    else:
        k = float(np.argmax(np.convolve(vol.sum(0), np.ones(5), "same")))
    # the surface has some thickness: its middle, not where the light was stopped
    near = np.abs(np.arange(n) - k) <= 3
    k = float(np.average(np.arange(n)[near], weights=vol.sum(0)[near] + 1e-12))
    return top - 0.5 - (k + 0.5) * dz


def _spread(P, a, b, w, cell):
    """Sample points over each splat (+-1.5 sigma along both axes, Gaussian weights that sum to w), in batches."""
    def steps(v):
        x = 3 * np.linalg.norm(v, axis=1) / cell            # cells the patch spans: samples at most one cell apart
        return np.minimum(np.searchsorted(_STEPS, np.where(x <= 1, 1, x + 1)), len(_STEPS) - 1)
    ka, kb = steps(a), steps(b)
    for ia, ib in np.unique(np.stack([ka, kb], 1), axis=0):
        u, v = (np.linspace(-1.5, 1.5, _STEPS[i]) if _STEPS[i] > 1 else np.zeros(1) for i in (ia, ib))
        uu, vv = (g.ravel() for g in np.meshgrid(u, v))
        g = np.exp(-0.5 * (uu ** 2 + vv ** 2))
        g /= g.sum()
        idx = np.flatnonzero((ka == ia) & (kb == ib))
        size = max(1, 2_000_000 // len(g))
        for k in range(0, len(idx), size):
            j = idx[k:k + size]
            Q = P[j, None] + uu[None, :, None] * a[j, None] + vv[None, :, None] * b[j, None]
            yield Q.reshape(-1, 3), (w[j, None] * g).ravel()


def _disc(radius: float, cell: float) -> np.ndarray:
    r = int(round(radius / cell))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def build(ply: str | Path | plyio.GaussianPly, cams: np.ndarray, cell: float = 0.05, height: float = 1.2) -> NavMap:
    """ply: z-up splats in metres (path or GaussianPly). cams: (N, 3) camera centres in the same coordinates.
    height: tallest part of the robot; what is higher (lamps, door heads) does not block it."""
    cams = np.asarray(cams, float).reshape(-1, 3)
    if not len(cams):
        raise ValueError("no camera positions")
    if not (0.01 <= cell <= 0.5 and LOW + SLICE <= height <= 3.0):
        raise ValueError(f"cell must be 0.01-0.5 m and the robot height {LOW + SLICE:.2f}-3 m")
    lo, hi = cams[:, :2].min(0) - REACH, cams[:, :2].max(0) + REACH
    lo = np.floor(lo / cell) * cell
    W, H = np.ceil((hi - lo) / cell).astype(int)
    layers = int(np.ceil((height - LOW) / SLICE - 1e-9))
    if W * H * (layers + 1) > MAX_CELLS * 4 or W * H > MAX_CELLS:
        raise ValueError(f"the map would have {W} x {H} cells; use a larger --cell")
    fz = floor_height(ply, cams)
    n = int(W * H)
    vol = np.zeros((layers + 1) * n, np.float32)              # layer 0 = floor, then obstacle slices
    for d in _blocks(ply):
        P, a, b, _, w = _splats(d)
        r = 1.5 * np.sqrt(a ** 2 + b ** 2)                    # half size of the sampled patch along x, y, z
        m = ((P[:, 2] + r[:, 2] > fz - FLOOR_BAND) & (P[:, 2] - r[:, 2] < fz + height)
             & (P[:, :2] + r[:, :2] > lo).all(1) & (P[:, :2] - r[:, :2] < hi).all(1) & (w > 1e-7))
        for Q, q in _spread(P[m], a[m], b[m], w[m] / cell ** 2, cell):
            h = Q[:, 2] - fz
            lay = np.where(np.abs(h) <= FLOOR_BAND, 0, np.floor((h - LOW) / SLICE).astype(int) + 1)
            ij = np.floor((Q[:, :2] - lo) / cell).astype(int)
            ok = ((np.abs(h) <= FLOOR_BAND) | (h >= LOW)) & (h < height)
            ok &= (ij >= 0).all(1) & (ij[:, 0] < W) & (ij[:, 1] < H)
            np.add.at(vol, lay[ok] * n + ij[ok, 1] * W + ij[ok, 0], q[ok].astype(np.float32))
    vol = vol.reshape(layers + 1, H, W)
    solid = (vol[1:] >= BLOCK_TAU).sum(0)
    occ = (solid > 0).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)       # specks one layer high = floaters
    tall = np.zeros(k, int)
    np.maximum.at(tall, lab.ravel(), solid.ravel())
    occ[((st[:, cv2.CC_STAT_AREA] < 3) & (tall <= 1))[lab]] = 0

    path = np.zeros((H, W), np.uint8)
    c = np.floor((cams[:, :2] - lo) / cell).astype(int)
    path[c[:, 1], c[:, 0]] = 1
    crossed = float(occ[path > 0].mean())
    haze = np.percentile(vol[1:].max(0)[path > 0], [50, 90])  # what stands on the path is haze: compare with BLOCK_TAU
    walked = cv2.dilate(path, _disc(WALKED, cell))
    occ[walked > 0] = 0
    floor = cv2.morphologyEx((vol[0] >= FLOOR_TAU).astype(np.uint8), cv2.MORPH_CLOSE, _disc(CLOSE_GAP, cell))
    free = ((floor | walked) & (1 - occ)).astype(np.uint8)
    lab = cv2.connectedComponents(free, connectivity=4)[1]
    free = np.isin(lab, np.unique(lab[walked > 0])) & (free > 0)

    grid = np.full((H, W), UNKNOWN, np.uint8)
    grid[free], grid[occ > 0] = FREE, OCCUPIED
    ys, xs = np.nonzero(grid != UNKNOWN)
    pad = int(np.ceil(0.5 / cell))
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    out = grid[y0:y1, x0:x1][::-1].copy()
    stats = {"floor_z": round(fz, 3), "camera_height": round(float(np.median(cams[:, 2])) - fz, 2),
             "camera_z_range": round(float(np.ptp(np.percentile(cams[:, 2], [2, 98]))), 2),
             "robot_height": height, "free_m2": round(float((out == FREE).sum()) * cell ** 2, 1),
             "occupied_cells": int((out == OCCUPIED).sum()), "path_through_obstacles": round(crossed, 3),
             "path_haze": [round(float(v), 2) for v in haze]}
    return NavMap(out, (float(lo[0] + x0 * cell), float(lo[1] + y0 * cell)), cell, stats)


def warnings(m: NavMap) -> list[str]:
    s, out = m.stats, []
    if s["path_through_obstacles"] > 0.05:
        out.append(f"the camera path runs through obstacles in {s['path_through_obstacles']:.0%} of its cells. A section "
                   "may be in the wrong place (see qa.json), or there is haze on the path")
    if not 0.8 <= s["camera_height"] <= 2.2:
        out.append(f"the camera is {s['camera_height']} m above the floor that was found: check the building's scale")
    if s["camera_z_range"] > 1.0:
        out.append(f"camera heights differ by {s['camera_z_range']} m: stairs and ramps are not supported")
    return out


def project_cameras(pr) -> np.ndarray:
    """Camera centres (N, 3) in the coordinates of the project's final PLY."""
    from . import schemas
    from .colmap import model as cm
    from .scope import camera_centers
    if pr.final_ply() == pr.joint_ply:
        rec = pr.joint / "joint.json"
        if rec.exists() and schemas.read_json(rec).get("layout") == "link":
            return np.array([im.center for im in cm.read_images(pr.link_model).values()]).reshape(-1, 3)
    out = []
    lay = schemas.read_json(pr.layout_json)["sections"]
    for s, p in pr.sections():
        C = camera_centers(p) if s.name in lay else None
        if C is not None and len(C):
            M = np.array(lay[s.name]["matrix_4x4"], float)
            out.append(C @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def write(m: NavMap, folder: str | Path, cams: np.ndarray | None = None) -> list[Path]:
    """nav_map.pgm + nav_map.yaml for Nav2, and nav_map_preview.png (camera path in red) to look at."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    H, W = m.grid.shape
    s = m.stats
    # free_thresh 0.196, not Nav2's newer default 0.25: grey 205 is (255 - 205) / 255 = 0.19608, and with 0.25
    # map_server reads every unknown cell as free
    text = (f"# FloorSplat: floor z {s['floor_z']} m, obstacles {LOW}-{s['robot_height']} m above it, building.ply coordinates\n"
            f"image: nav_map.pgm\nmode: trinary\nresolution: {m.cell}\n"
            f"origin: [{m.origin[0]:.4f}, {m.origin[1]:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    k = max(1, 1200 // max(H, W))
    img = cv2.cvtColor(np.kron(m.grid, np.ones((k, k), np.uint8)), cv2.COLOR_GRAY2BGR)
    for x, y in (np.asarray(cams, float)[:, :2] if cams is not None else ()):
        c = int((x - m.origin[0]) / m.cell * k), int((H - (y - m.origin[1]) / m.cell) * k)
        cv2.circle(img, c, max(1, k // 3), (40, 40, 220), -1)
    out = []
    for name, data in (("nav_map.pgm", b"P5\n%d %d\n255\n" % (W, H) + m.grid.tobytes()),
                       ("nav_map_preview.png", cv2.imencode(".png", img)[1].tobytes()),
                       ("nav_map.yaml", text.encode("ascii"))):
        tmp = folder / (name + ".tmp")
        tmp.write_bytes(data)
        replace_retry(tmp, folder / name)
        out.append(folder / name)
    return out
