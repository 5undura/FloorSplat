"""Real-size cue from video: camera height (how many m above the floor it was shot). Corrects final size when floor-plan
scale is unknown (estimated).

Why: single-camera SfM does not know real size. Registration fits to the floor-plan route (priors), so floor-plan scale
error k (floor-plan coords = k x real) stays in model xy. All route points have the same height (camera_height, default
1.4), so the z constraint does not fight xy scale and only shifts height: after direct fit (pair_verify.fit_to_priors)
mean camera z = 1.4, and the floor sits at 1.4 - k x h_real. So "camera height above floor measured in model / assumed
camera height" = k.

measure_floor(): histogram (2 cm bins) of height difference dz of registered points (track >= 3) relative to the nearest
camera (horizontal)
  -> lowest distinct peak below the camera (at least half the largest peak) = floor; median of points within ±6 cm of
  it. Wall points spread evenly in height as background; the floor (terrazzo, tile joints) is a sharp peak. Higher peaks
  like desk tops are avoided by picking the 'lowest'. Ceiling measured the same way (highest peak above) (log only:
  basement ceilings are pipes/white surfaces, less reliable). Cameras split into CHUNKS groups by capture order, floor
  height per group -> spread = measurement uncertainty.
combine(): inverse-variance weighting of log k between the floor-plan estimate (prior: mean 0, rel_sigma
= plan.source.scale.rel_sigma) and camera-height cues
  (rel_sigma = sqrt((camera_height_sigma / h)^2 + spread^2)). If the cues disagree with the prior by more than 2.5σ,
  the floor-plan estimate is treated as badly wrong and only video cues are used (logged prior_dropped).
"""
from __future__ import annotations

import math

import numpy as np

BIN = 0.02
MIN_TRACK = 3
MAX_R = 8.0              # only points within this horizontal distance of a camera (floor-plan units)
CHUNKS = 6
PEAK_FRAC = 0.5
PROMINENCE = 3.0         # peak / local background
OUTLIER_SIGMA = 2.5
MAX_BELOW = 0.12         # a floor with more of the points under it is a table (right floors up to 0.08, tables from 0.18)
PLANE_TILT = 6.0         # deg, floor_plane: tilt left after leveling
PLANE_BELOW = 0.03       # floor_plane: at most this share of the points under the floor (stray points)
PLANE_SUPPORT = 0.03     # floor_plane: (points on it - under it) / all points. Rooms without floor points: up to 0.024
PLANE_FREE = 0.5         # or, from PLANE_GUESS on, this share of its points with no wall above them (without floor: up to 0.33)
PLANE_GUESS = 0.008
PATH_CONE = 0.5          # path_floor: points within this x their depth of the walked path, i.e. what is steeply under it
PATH_PARTS = 30          # path_floor: the path is cut into this many parts, each has one vote
PATH_TOL = 0.08          # path_floor: a level is +-8% of the camera height thick, clearly deeper is 15%
PATH_AGREE = 1.25        # floor found from all points and level under the path within this factor: they confirm each other
MIRROR_LEVEL = 0.25      # mirrored_ceiling: share of the path that must show the floor and the ceiling (real floors up to 0.07, mirrored ones from 0.36)
MIRROR_SHARE = 0.65      # mirror_floor: share of the deeper points with a twin above (real floors up to 0.64, mirrored 5% of the points: from 0.92 in a flat)
# outside this, treated as a bad measurement and unused (real evacuation-map estimates were off by up to 0.5x)
K_MIN, K_MAX = 0.25, 4.0


def _nearest_cam(xy_pts: np.ndarray, xy_cam: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(xy_cam).query(xy_pts)
        return np.asarray(i), np.asarray(d)
    except ImportError:
        idx, dist = np.empty(len(xy_pts), int), np.empty(len(xy_pts))
        for a in range(0, len(xy_pts), chunk):
            D = np.linalg.norm(xy_pts[a:a + chunk, None, :] - xy_cam[None], axis=2)
            idx[a:a + chunk] = D.argmin(1)
            dist[a:a + chunk] = D.min(1)
        return idx, dist


def _peak(dz: np.ndarray, lo: float, hi: float, lowest: bool) -> float | None:
    """Among histogram (2 cm) peaks in [lo, hi] more than PROMINENCE times the local background (median over ±30 cm
    excluding center ±8 cm) and at least PEAK_FRAC of the most prominent, the lowest/highest -> median of points within
    ±3 bins. None if none."""
    sel = dz[(dz >= lo) & (dz <= hi)]
    if len(sel) < 20:
        return None
    edges = np.arange(lo, hi + BIN, BIN)
    h, _ = np.histogram(sel, edges)
    k = np.array([1, 2, 3, 2, 1], float)
    hs = np.convolve(h, k / k.sum(), mode="same")
    pad = np.pad(hs, 15, mode="edge")
    cand = []
    for i in range(1, len(hs) - 1):
        if not (hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0):
            continue
        win = np.r_[pad[i:i + 11], pad[i + 20:i + 31]]       # i-15..i-5, i+5..i+15
        bg = float(np.median(win))
        if hs[i] >= PROMINENCE * bg + 4:
            cand.append((i, hs[i] - bg))
    if not cand:
        return None
    top = max(v for _, v in cand)
    good = [i for i, v in cand if v >= PEAK_FRAC * top]
    i = min(good) if lowest else max(good)
    c = (edges[i] + edges[i + 1]) / 2
    near = sel[np.abs(sel - c) <= 3 * BIN]
    return float(np.median(near)) if len(near) else float(c)


def measure_floor(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                  h_guess: float = 1.4) -> dict:
    """C: camera centers (capture order, N,3), X: 3D points (M,3). z up (leveled model).
    Returns {"ok", "floor_z", "ceiling_z", "cam_height", "cam_height_chunks", "spread_rel", "n_floor", "n_points",
    "reason"}."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    out: dict = {"ok": False, "n_points": int(len(X))}
    if len(C) < 5 or len(X) < 50:
        out["reason"] = "too few cameras/points"
        return out
    if track_len is not None:
        X = X[np.asarray(track_len) >= MIN_TRACK]
    idx, dist = _nearest_cam(X[:, :2], C[:, :2])
    keep = dist < MAX_R
    X, idx = X[keep], idx[keep]
    dz = X[:, 2] - C[idx, 2]
    span = 4.0 * max(h_guess, 0.5)
    f = _peak(dz, -span, -0.3 * h_guess, lowest=True)
    if f is None:
        out["reason"] = "no floor point peak below cameras (floor not visible or textureless)"
        return out
    n_floor = int((np.abs(dz - f) <= 3 * BIN).sum())
    chunks = []
    order = np.arange(len(C))
    for part in np.array_split(order, min(CHUNKS, max(1, len(C) // 10))):
        m = np.isin(idx, part)
        g = _peak(dz[m], f - 0.25 * h_guess, f + 0.25 * h_guess, lowest=True) if m.sum() >= 40 else None
        if g is not None:
            chunks.append(-g)
    ch = np.array(chunks, float)
    n_parts = min(CHUNKS, max(1, len(C) // 10))
    if n_parts >= 3 and len(ch) < 2:
        out["reason"] = f"floor peak seen in only {len(ch)} of {n_parts} capture chunks (unreliable)"
        return out
    h = -f
    spread = float(1.4826 * np.median(np.abs(ch - np.median(ch))) / h) if len(ch) >= 3 else 0.1
    c = _peak(dz, 0.2 * h_guess, span, lowest=False)
    floor_z = float(np.median(X[np.abs(dz - f) <= 3 * BIN, 2]))
    out.update({"ok": True, "floor_z": floor_z, "cam_height": h, "cam_height_chunks": [round(v, 4) for v in chunks],
                "spread_rel": spread, "n_floor": n_floor,
                "ceiling_z": (floor_z + h + c) if c is not None else None,
                "room_height": (h + c) if c is not None else None})
    return out


STEP_GUESS = 0.08       # m between consecutive kept frames (slow walk at the extract defaults), for unit_free


ROOM_GUESS = 2.8        # m, vertical extent of the points (floor to ceiling) for the second unit guess
CONSISTENT = math.log(1.6)   # measured camera height within 1.6x of the assumed one = the unit guess was right


def _scaled(C, X, track_len, h_guess, s0):
    out = measure_floor(C * s0, X * s0, track_len, h_guess)
    for k in ("floor_z", "cam_height", "ceiling_z", "room_height"):
        if out.get(k) is not None:
            out[k] = out[k] / s0
    if out.get("cam_height_chunks"):
        out["cam_height_chunks"] = [round(v / s0, 6) for v in out["cam_height_chunks"]]
    out["unit_guess"] = s0
    return out


def _miss(out, s0, h_guess):
    """How far the camera height measured at unit guess s0 is from the assumed one (log ratio; inf = no floor)."""
    if not out.get("ok") or not out.get("cam_height") or out["cam_height"] <= 0:
        return math.inf
    return abs(math.log(out["cam_height"] * s0 / h_guess))


def _peak_floor_any_unit(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                           h_guess: float = 1.4) -> dict:
    """measure_floor for models in arbitrary units (no floor plan fit): the search works in metres (2 cm bins, 8 m
    radius, floor 0.3-4x the assumed camera height below), so measure on a copy scaled by a unit guess and scale the
    lengths back. First guess: median camera step = STEP_GUESS m. That is off when frames are sparse (photo folders,
    every 15th frame) or the camera mostly turns on the spot (small rooms); then the floor falls outside the search
    window or a wrong peak is taken. So if the camera height measured at the first guess is not within 1.6x of the
    assumed one, also try: vertical extent of the points = ROOM_GUESS m, and the step guess x 1/4 and x 4, and keep the
    most consistent. The kept guess is refined once (re-measured at the scale its own floor implies) so bins and windows
    are in metres. Adds "unit_guess" (the factor used) and "unit_guess_from"."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    step = np.linalg.norm(np.diff(C, axis=0), axis=1) if len(C) > 1 else np.zeros(0)
    step = step[step > 0]
    s_step = STEP_GUESS / float(np.median(step)) if len(step) else 1.0
    out = _scaled(C, X, track_len, h_guess, s_step)
    out["unit_guess_from"] = "camera step"
    if _miss(out, s_step, h_guess) <= CONSISTENT or len(X) < 50:
        return out
    guesses = [("camera step", s_step)]
    Z = X[np.asarray(track_len) >= MIN_TRACK, 2] if track_len is not None and len(track_len) == len(X) else X[:, 2]
    if len(Z) >= 50:
        ext = float(np.subtract(*np.percentile(Z, [98, 2])))
        if ext > 0:
            guesses.append(("point height extent", ROOM_GUESS / ext))
    guesses += [("camera step x1/4", s_step / 4), ("camera step x4", s_step * 4)]
    best, best_miss = out, _miss(out, s_step, h_guess)
    for name, s0 in guesses[1:]:
        o = _scaled(C, X, track_len, h_guess, s0)
        o["unit_guess_from"] = name
        mi = _miss(o, s0, h_guess)
        if mi < best_miss:
            best, best_miss = o, mi
    if not math.isfinite(best_miss):
        return out
    s1 = h_guess / best["cam_height"]                        # the scale this floor implies
    o = _scaled(C, X, track_len, h_guess, s1)
    if _miss(o, s1, h_guess) <= best_miss:
        o["unit_guess_from"] = best["unit_guess_from"] + ", refined"
        best = o
    best["unit_guess_tried"] = [[n, round(s, 6)] for n, s in guesses]
    return best


def share_below(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None, h: float) -> float:
    """Share of the points clearly (12%) deeper under their nearest camera than h. Points farther than 6 h from every camera
    do not count: a street seen through the windows of an upper floor lies under the floor without making it a table."""
    if track_len is not None and len(track_len) == len(X):
        X = X[np.asarray(track_len) >= MIN_TRACK]
    if not len(X):
        return 0.0
    idx, d = _nearest_cam(X[:, :2], C[:, :2])
    near = d < 6 * h
    return float((C[idx, 2] - X[:, 2] > 1.12 * h)[near].mean()) if near.any() else 0.0


def floor_plane(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None) -> dict | None:
    """The lowest strong plane within PLANE_TILT of horizontal, in any unit. A handheld camera goes up and down, which
    smears a floor measured against each camera's own height, and furniture then makes the stronger peak; the floor
    itself stays flat. -> {"cam_height", "floor_z" (under the median camera), "support", "tilt_deg"} or None."""
    if track_len is not None and len(track_len) == len(X):
        X = X[np.asarray(track_len) >= MIN_TRACK]
    if len(C) < 5 or len(X) < 50:
        return None
    c = np.median(C, 0)
    deep = float(c[2] - np.quantile(X[:, 2], 0.02))            # nearly the floor already: sets the unit
    if deep <= 0:
        return None
    X = X[_nearest_cam(X[:, :2], C[:, :2])[1] < 6 * deep]
    if len(X) < 50:
        return None
    if len(X) > 20000:
        X = X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
    Y, K, b = X - c, C - c, deep / 70

    def depth(P, tx, ty):
        return P[:, 0] * tx + P[:, 1] * ty - P[:, 2]

    def judge(tx, ty):
        """(points on the plane - points under it, depth) of the best depth for this tilt."""
        h = depth(Y, tx, ty)
        n = np.bincount((h[(h > 0.5 * deep) & (h < 1.5 * deep)] / b).astype(int), minlength=8)
        on = np.convolve(n, [1, 1, 1], "same")
        under = np.r_[np.cumsum(n[::-1])[::-1][3:], np.zeros(3)] + (h >= 1.5 * deep).sum()
        v = np.where(under <= PLANE_BELOW * len(Y), on - under, -1.0)
        k = int(v.argmax())
        return float(v[k]), (k + 0.5) * b, tx, ty
    grid = np.tan(np.radians(np.arange(-PLANE_TILT, PLANE_TILT + 0.1, 1.5)))
    best = max((judge(x, y) for x in grid for y in grid), key=lambda r: r[0])
    for step in (0.75, 0.3):
        d = np.tan(np.radians(step))
        best = max([best] + [judge(best[2] + i * d, best[3] + k * d) for i in (-1, 0, 1) for k in (-1, 0, 1)], key=lambda r: r[0])
    v, h0, tx, ty = best
    if v <= 0:
        return None
    h = depth(Y, tx, ty)
    on = np.abs(h - h0) < 2 * b
    # the lower edge of the walls is as flat as a floor, but has the wall above it
    cell = np.floor(Y[:, :2] / (deep / 14)).astype(np.int64) @ np.array([1, 1 << 24])
    above = (h < h0 - 4 * b) & (h > 0.3 * h0)
    free = float((~np.isin(cell[on], cell[above])).mean())
    cam_h = float(np.median(h[np.abs(h - h0) < 2 * b]) - np.median(depth(K, tx, ty)))
    return {"cam_height": cam_h, "floor_z": float(c[2]) - cam_h, "support": v / len(Y), "free": free,
            "tilt_deg": round(math.degrees(math.hypot(tx, ty)), 2)}


def _under_path(C: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points steeply under the walked path -> (depth under the path there, part of the path 0..PATH_PARTS-1)."""
    n = len(C)
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    t = np.linspace(0, n - 1, max(2, min(4000, n * 10)))
    t = t[step[np.minimum(t.astype(int), n - 2)] <= 8 * np.median(step)]       # a jump between two frames is no path
    if not len(t):
        return np.zeros(0), np.zeros(0, int)
    P = np.stack([np.interp(t, np.arange(n), C[:, k]) for k in range(3)], 1)
    i, r = _nearest_cam(X[:, :2], P[:, :2])
    dz = P[i, 2] - X[:, 2]
    k = (dz > 0) & (r < PATH_CONE * dz)
    return dz[k], (t[i[k]] / n * PATH_PARTS).astype(int)


def _votes(part: np.ndarray, total: np.ndarray) -> int:
    n = np.bincount(part, minlength=PATH_PARTS)
    return int(((n >= 2) & (n >= 0.1 * total)).sum())


def path_floor(C: np.ndarray, X: np.ndarray) -> dict | None:
    """The level one walks on: what lies steeply under the path at one depth in many parts of the path, with little seen
    deeper. A storey under a bridge is hidden there by the bridge, and depth under the path itself also works on stairs.
    Any unit. -> {"cam_height", "votes", "deeper" (parts that see clearly deeper points), "parts", "clear"} or None."""
    D, g = _under_path(C, X)
    if len(D) < 5:
        return None
    total, best = np.bincount(g, minlength=PATH_PARTS), None
    for h in np.geomspace(np.quantile(D, 0.02), D.max(), 200):
        on = np.abs(D / h - 1) < PATH_TOL
        v, u = _votes(g[on], total), _votes(g[D > 1.15 * h], total)
        if best is None or (v - u, on.sum()) > best[0]:
            best = ((v - u, on.sum()), h, v, u)
    _, h, v, u = best
    near, parts = D[np.abs(D / h - 1) < PATH_TOL], int((total >= 2).sum())
    return {"cam_height": float(np.median(near)) if len(near) else float(h), "votes": v, "deeper": u, "parts": parts,
            "clear": v >= 3 and v >= 0.4 * parts and u <= v / 3}


def _twins(tree, P: np.ndarray, z0: float, tol: float, shift: float = 0.0) -> float:
    """Share of the points P with a point of tree at their mirror image across height z0 (moved sideways by shift)."""
    return float((tree.query(P * [1, 1, -1] + [shift, shift, 2 * z0], distance_upper_bound=tol)[0] < tol).mean())


def mirror_floor(C: np.ndarray, X: np.ndarray) -> float | None:
    """A polished floor shows the room upside down, and SfM puts points there. Depth (under the median camera) of the level
    under which most points have a twin at the same place above it, or None. Twins of the same points shifted sideways
    are counted too: where these are common as well, the points are just dense."""
    from scipy.spatial import cKDTree
    if len(X) > 20000:
        X = X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
    cz = float(np.median(C[:, 2]))
    dep = cz - X[:, 2]
    if (dep > 0).sum() < 50:
        return None
    tree, best, end = cKDTree(X), (0.0, 0.0, 0.0), float(np.quantile(dep, 0.995))
    for h in np.geomspace(0.1 * end, 0.9 * end, 60):
        P = X[dep > 1.15 * h]
        if len(P) < max(30, 0.005 * len(X)):
            break
        P = P[np.linspace(0, len(P) - 1, min(len(P), 800)).astype(int)]
        twin, other = _twins(tree, P, cz - h, 0.06 * h), _twins(tree, P, cz - h, 0.06 * h, 0.4 * h)
        if twin > best[0]:
            best = (twin, other, float(h))
    if best[0] <= MIRROR_SHARE or best[1] >= 0.5 * best[0]:
        return None
    # walls alone look mirrored about any height; a real floor below it has no twin above, a mirrored ceiling has
    h, p = best[2], path_floor(C, X)
    if p is not None and p["clear"] and p["cam_height"] > 1.15 * h:
        L = X[np.abs(dep / p["cam_height"] - 1) < PATH_TOL]
        L = L[_nearest_cam(L[:, :2], C[:, :2])[1] < PATH_CONE * p["cam_height"]]
        if len(L) and _twins(tree, L, cz - h, 0.06 * h) < 0.5:
            return None
    return h


def mirrored_ceiling(C: np.ndarray, X: np.ndarray) -> float | None:
    """The lamps of the ceiling in a polished floor can be the clearest level under the path, with too few points for
    mirror_floor. It then lies as far under the floor as the ceiling is above it: depth = 2 x floor + ceiling above the
    camera. -> depth of a floor (under the median camera) that explains path_floor's level that way, or None."""
    p = path_floor(C, X)
    if p is None:
        return None
    up = np.array([1, 1, -1])
    (D, g), (U, gu), H = _under_path(C, X), _under_path(C * up, X * up), p["cam_height"]
    total, total_u = np.bincount(g, minlength=PATH_PARTS), np.bincount(gu, minlength=PATH_PARTS)
    parts, parts_u = int((total >= 2).sum()), int((total_u >= 2).sum())
    if not parts or not parts_u:
        return None
    best = (0.0, 0, 0.0)
    for h in np.geomspace(0.15 * H, 0.45 * H, 60):
        on = np.abs(D / h - 1) < PATH_TOL
        v, u = _votes(g[on], total), _votes(gu[np.abs(U - (H - 2 * h)) < PATH_TOL * H], total_u)
        best = max(best, (min(v / parts, u / parts_u), int(on.sum()), float(h)))
    return best[2] if best[0] >= MIRROR_LEVEL else None


def measure_floor_any_unit(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                           h_guess: float = 1.4) -> dict:
    """Floor of a model in arbitrary units: _peak_floor_any_unit, unless it finds no floor or a good part of the points
    lies under what it found (a table): then floor_plane, if there is one ("from": "floor plane"). The result is then
    held against the level under the walked path (_confirmed): "unsure" says why the size is only a guess.
    Public flat with sensor depth (experiments/floor_size, 12-24): peaks alone were within 10% in 12 of 31 stretches."""
    return _confirmed(_peak_floor_any_unit, C, X, track_len, h_guess)


def measure_floor_checked(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                          h_guess: float = 1.4) -> dict:
    """measure_floor (model already in metres) with the same checks and fallbacks as measure_floor_any_unit."""
    return _confirmed(measure_floor, C, X, track_len, h_guess)


def _confirmed(measure, C, X, track_len, h_guess: float) -> dict:
    """measure + _checked + _on_path, without the mirrored points of a polished floor."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    if len(C) < 5 or len(X) < 50:
        return _checked(measure(C, X, track_len, h_guess), C, X, track_len, h_guess)
    tl = np.asarray(track_len) if track_len is not None and len(track_len) == len(X) else np.full(len(X), MIN_TRACK)
    cz = float(np.median(C[:, 2]))
    mir = mirror_floor(C, X[tl >= MIN_TRACK])
    mir = mirrored_ceiling(C, X[tl >= MIN_TRACK]) if mir is None else mir
    if mir is not None:
        k = cz - X[:, 2] < 1.1 * mir
        p = path_floor(C, X[k & (tl >= MIN_TRACK)])
        if p is not None and p["votes"] >= 3:
            return {**_on_path(measure, C, X[k], tl[k], h_guess), "mirror_depth": mir}
    out = _on_path(measure, C, X, tl, h_guess)
    if mir is not None and out.get("ok") and cz - out["floor_z"] > 1.5 * mir:
        # nothing underfoot at the mirror level: walls that go on below look the same as a mirrored room
        out["unsure"] = "the points under the floor may be reflections"
    return out


def _on_path(measure, C, X, tl, h_guess: float) -> dict:
    """measure + _checked, compared with path_floor: agree -> kept; the path level is clear but elsewhere -> that one
    ("from": "under the path"); no clear level under the path -> "unsure" (kept, or the path level where most of the
    path has it above what was found)."""
    cz = float(np.median(C[:, 2]))
    out = _checked(measure(C, X, tl, h_guess), C, X, tl, h_guess)
    p = path_floor(C, X[tl >= MIN_TRACK])
    if out.get("ok"):
        h = cz - out["floor_z"]
        h = h if 0.5 < h / out["cam_height"] < 2.0 else out["cam_height"]
    else:
        h = None

    def level(how, height, **kw):
        return {"ok": True, "n_points": int(len(X)), "from": how, "floor_z": cz - height, "cam_height": height,
                "cam_height_chunks": [], "spread_rel": 0.1, "ceiling_z": None, "room_height": None,
                "unit_guess": h_guess / height, "unit_guess_from": how, "path": p,
                "other": {"cam_height": h, "reason": out.get("reason")}, **kw}

    def near(height):
        return bool(height) and abs(math.log(height / p["cam_height"])) < math.log(PATH_AGREE)
    if p is not None:
        out["path"] = p
        if p["clear"]:
            low = h_guess / out["unit_guess"] if not h and out.get("unit_guess_from") == "lowest points" else None
            return out if near(h) else level("lowest points", low) if near(low) else level("under the path", p["cam_height"])
        if h and h > p["cam_height"] and not near(h) and p["votes"] >= 0.6 * p["parts"]:
            # most of the path runs over a nearer level, but parts of it see past that: a bridge with open sides
            return level("under the path", p["cam_height"], unsure="deeper points are seen under the walked level too")
    if h:
        out["unsure"] = "too few points under the walked path to confirm the floor" if p is None or p["votes"] < 3 else \
            "no clear floor level under the walked path"
    return out


def _checked(out: dict, C, X, track_len, h_guess: float) -> dict:
    C, X = np.asarray(C, float), np.asarray(X, float)
    if out.get("ok"):
        out["share_below"] = round(share_below(C, X, track_len, out["cam_height"]), 3)
        if out["share_below"] <= MAX_BELOW:
            return out
    p = floor_plane(C, X, track_len)
    if p is None or p["support"] < PLANE_GUESS or p["cam_height"] <= 0:
        return out
    if p["support"] < PLANE_SUPPORT and p["free"] < PLANE_FREE:
        # maybe only the lower edge of the walls: no floor, but a far better size guess than the camera step
        why = out.get("reason") or f"{out['share_below']:.0%} of the points lie under the strongest level"
        return {"ok": False, "n_points": int(len(X)), "reason": f"floor not clear: {why}",
                "unit_guess": h_guess / p["cam_height"], "unit_guess_from": "lowest points"}
    return {"ok": True, "n_points": int(len(X)), "from": "floor plane", "floor_z": p["floor_z"], "cam_height": p["cam_height"],
            "cam_height_chunks": [], "spread_rel": 0.1, "ceiling_z": None, "room_height": None,
            "unit_guess": h_guess / p["cam_height"], "unit_guess_from": "floor plane",
            "plane": {"support": round(p["support"], 4), "tilt_deg": p["tilt_deg"], "free": round(p["free"], 3)},
            "peak": {"cam_height": out.get("cam_height"), "share_below": out.get("share_below"), "reason": out.get("reason")}}


def measure_model(model, h_guess: float = 1.4) -> dict:
    """cmodel.Model -> measure_floor (cameras in name order = capture order)."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]) if pts else np.zeros((0, 3))
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return measure_floor(C, X, tl, h_guess)


def camera_cue(meas: dict, h_assumed: float, cam_sigma_m: float) -> dict | None:
    """Floor measurement -> scale cue {"k", "rel_sigma", "h_model", "h_assumed"}. k = floor-plan coords / real."""
    if not meas.get("ok") or h_assumed <= 0:
        return None
    k = meas["cam_height"] / h_assumed
    rs = math.sqrt((cam_sigma_m / h_assumed) ** 2 + meas.get("spread_rel", 0.1) ** 2)
    return {"k": k, "rel_sigma": rs, "h_model": meas["cam_height"], "h_assumed": h_assumed}


def combine(prior_rel_sigma: float, cues: list[dict], outlier_sigma: float = OUTLIER_SIGMA) -> dict:
    """Floor-plan scale prior (log k ~ N(0, σp)) + cues (log k_i ~ N(log k, σ_i)) -> {"k", "rel_sigma", "factor",
    "prior_dropped", "used", "message"}. factor = 1/k = multiplier for final size."""
    cues = [c for c in cues if c and K_MIN <= c["k"] <= K_MAX]
    if not cues:
        return {"k": 1.0, "rel_sigma": prior_rel_sigma, "factor": 1.0, "prior_dropped": False, "used": 0,
                "message": "no scale cue found in video; keeping floor-plan estimated scale"}
    w = np.array([1 / c["rel_sigma"] ** 2 for c in cues])
    lk = np.array([math.log(c["k"]) for c in cues])
    lc, sc = float((w * lk).sum() / w.sum()), 1 / math.sqrt(w.sum())
    dropped = abs(lc) > outlier_sigma * math.sqrt(sc ** 2 + prior_rel_sigma ** 2)
    if dropped:
        lk_post, s_post = lc, sc
    else:
        wp = 1 / prior_rel_sigma ** 2
        lk_post = (w * lk).sum() / (w.sum() + wp)
        s_post = 1 / math.sqrt(w.sum() + wp)
    k = math.exp(lk_post)
    msg = (f"scale from video: camera height gives floor plan = {k:.3f}x real, x{1 / k:.3f} (±{s_post * 100:.0f}%)"
           + ("; far from floor-plan estimate, video value only" if dropped else ""))
    return {"k": k, "rel_sigma": s_post, "factor": 1 / k, "prior_dropped": bool(dropped), "used": len(cues),
            "k_cues": math.exp(lc), "message": msg}


def plan_for_section(plan, colmap_dir):
    """If register moved the floor for a section by floor-plan scale estimate (register.json scale_cue.applied), convert
    plan heights (ceiling, door, guessed real m) to floor-plan coords: height above floor x k (k = camera-height cue).
    xy unchanged. Returns (plan, k or None). Original plan.json is not modified. Used by walls, snap, cleanup, fill (to
    put the ceiling plane near the real model ceiling; otherwise with k=1.3 the ceiling sits 0.8 m low)."""
    import copy
    from pathlib import Path

    from .. import schemas
    f = Path(colmap_dir) / "register.json"
    try:
        sc = (schemas.read_json(f).get("scale_cue") or {}) if f.exists() else {}
    except Exception:  # noqa: BLE001
        return plan, None
    cue = sc.get("cue") or {}
    if not sc.get("applied") or not cue.get("k"):
        return plan, None
    k = float(cue["k"])
    p2 = copy.deepcopy(plan)
    for r in p2.rooms:
        if r.ceiling_z is not None:
            r.ceiling_z = r.floor_z + (r.ceiling_z - r.floor_z) * k
    for d in p2.doors:
        d.height = d.height * k
    return p2, k
