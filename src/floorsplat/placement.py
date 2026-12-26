"""Section placement helpers (12-05, used by merge). Places sections registered without a walking route
(old registration import, LingBot without path) in floor plan coordinates.

1) layout_v4 input conversion (an older per-section layout file format)
   - matrix = COLMAP model coordinates -> old building coordinates.
     "_convention": "Brush/3DGS y-down: floor y=0, up=-y, 1 unit=1 m".
   - FloorSplat floor plan coordinates are z-up (x right, y up on the plan, floor z = 0).
     Fixed y-down -> z-up rotation AX = [x=X, y=Z, z=-Y] (the only one with determinant +1: z = -Y, x = X gives y = Z).
     merge.layout_axes (auto = only when a floor plan exists).
   - The horizontal origin/orientation of old building coordinates differs from the floor plan (plan.json) ->
     give G (building z-up -> plan) as top-level "to_plan_4x4" or "to_plan": {"yaw_deg", "shift": [x, y(, z)], "scale"},
     or with merge.layout_to_plan auto, for each layout section with captured rooms (scope.json, project.yaml rooms),
     pair mean camera center -> room floor center and fit yaw + shift (2D Umeyama, 2+ rooms; 1 room = shift only;
     scale fixed at 1. With 3+, drop the one with the largest residual and refit).
   - Final start placement M = G AX M_v4. Merge's seam image alignment then refines it by attaching to neighbors
     (corridor etc.) (if within 3 m / 20° of the start placement).
2) Room hint placement (room_hint): rough placement of an unplaced section from its chosen captured room.
   Gimbal level (pair_verify.level_rotation) -> scale from camera height (scale_cue.measure_floor, h = camera_height)
   -> plan_search: 4 orientations (90° apart, dominant horizontal direction of the wall-band points, floor + 0.4..1.9 m,
      along the longest edge of the captured rooms) x sizes x every position that keeps the cameras in the captured rooms
   -> score = fraction of points within 0.15 m of a wall of the plan (any room: what is seen through an opening decides
      which way round a corridor is) - fraction of cameras outside the captured rooms
      + bonus for start/end near a door (videos usually start and end at a door).
   If a different placement scores within 0.05, the result is recorded as ambiguous and merge warns, naming the others;
   it also warns when fewer than half of the wall points are on plan walls (poor_fit).
"""
from __future__ import annotations

import math
import re

import numpy as np

AX_Y_DOWN = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])   # (X,Y,Z) y-down -> (X, Z, -Y)
AX_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])     # (X,Y,Z) y-up  -> (X, -Z, Y)


# ---------------------------------------------------------------- layout_v4 conversion

def room_aspect(room) -> float:
    """Long / short side of a plan room's floor (principal axes): a corridor is long and narrow whatever it is called
    (P14-8)."""
    P = np.asarray(room.floor, float)
    if len(P) < 3:
        return 1.0
    Q = P - P.mean(0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    ext = np.ptp(Q @ Vt.T, axis=0)
    return float(ext.max() / max(ext.min(), 1e-6))

def up_axis(d: dict) -> str | None:
    """Up axis of the input layout: "-y" | "y" | "z" | None (unknown). Top-level "up_axis" first,
    else from the "_convention" text."""
    u = d.get("up_axis")
    if u in ("-y", "y", "z"):
        return u
    txt = str(d.get("_convention", "")).lower()
    if re.search(r"y[\s_-]*down|up\s*=\s*-y", txt):
        return "-y"
    if re.search(r"y[\s_-]*up|up\s*=\s*\+?y\b", txt):
        return "y"
    if re.search(r"z[\s_-]*up", txt):
        return "z"
    return None


def axes_matrix(up: str | None) -> np.ndarray:
    return {"-y": AX_Y_DOWN, "y": AX_Y_UP}.get(up, np.eye(4)).copy()


def rot_z(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def to_plan_given(d: dict) -> tuple[np.ndarray | None, dict]:
    """Building -> plan transform given in the input. (None, {}) if absent."""
    if d.get("to_plan_4x4") is not None:
        M = np.asarray(d["to_plan_4x4"], float)
        if M.shape != (4, 4):
            raise ValueError("to_plan_4x4 must be 4x4")
        return M, {"how": "given", "key": "to_plan_4x4"}
    tp = d.get("to_plan")
    if isinstance(tp, dict):
        sh = [float(v) for v in (tp.get("shift") or [0.0, 0.0])]
        sh = (sh + [0.0, 0.0, 0.0])[:3]
        s = float(tp.get("scale", 1.0))
        M = rot_z(float(tp.get("yaw_deg", 0.0)))
        M[:3, :3] *= s
        M[:3, 3] = sh
        return M, {"how": "given", "key": "to_plan", **{k: tp.get(k) for k in ("yaw_deg", "shift", "scale")}}
    return None, {}


def polygon_centroid(poly) -> tuple[np.ndarray, float]:
    """Area centroid (2,) and area of a floor polygon."""
    P = np.asarray(poly, float)[:, :2]
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return P.mean(0), 0.0
    return np.array([((x + x2) * cr).sum(), ((y + y2) * cr).sum()]) / (6.0 * a), abs(a)


def rooms_centroid(plan, ids) -> tuple[np.ndarray, float] | None:
    """For several rooms, area-weighted mean (2,) and mean floor_z."""
    rs = [r for r in plan.rooms if r.id in set(ids)]
    if not rs:
        return None
    cs = [polygon_centroid(r.floor) for r in rs]
    w = np.array([max(a, 1e-6) for _, a in cs])
    c = (np.array([c for c, _ in cs]) * w[:, None]).sum(0) / w.sum()
    return c, float(np.mean([r.floor_z for r in rs]))


def fit_2d(src: np.ndarray, dst: np.ndarray, allow_scale: bool = False) -> tuple[float, float, np.ndarray]:
    """dst ~= s R(yaw) src + t (2D). Returns (yaw_deg, s, t (2,)). With 1 point, translation only."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    if len(src) == 1:
        return 0.0, 1.0, dst[0] - src[0]
    ms, md = src.mean(0), dst.mean(0)
    a = (src[:, 0] - ms[0]) + 1j * (src[:, 1] - ms[1])
    b = (dst[:, 0] - md[0]) + 1j * (dst[:, 1] - md[1])
    z = (np.conj(a) * b).sum()
    yaw = math.atan2(z.imag, z.real)
    s = float(abs(z) / max((np.abs(a) ** 2).sum(), 1e-12)) if allow_scale else 1.0
    c, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -sn], [sn, c]])
    t = md - s * R @ ms
    return math.degrees(yaw), s, t


def fit_to_plan_rooms(pairs: list[tuple[str, np.ndarray, np.ndarray, float]], allow_scale: bool = False,
                      drop_k: float = 2.5, drop_min_m: float = 1.0) -> tuple[np.ndarray | None, dict]:
    """pairs = [(section, mean building z-up camera center (3,), room center (2,), room floor_z)]
    -> G 4x4 (building -> plan), record.
    With 3+, drop the single largest one whose residual exceeds both median x drop_k and drop_min_m, and refit."""
    if not pairs:
        return None, {"how": "none", "reason": "no layout section with a captured room"}
    names = [p[0] for p in pairs]
    S = np.array([p[1][:2] for p in pairs], float)
    D = np.array([p[2] for p in pairs], float)
    use = np.ones(len(pairs), bool)
    dropped = []
    for _ in range(2):
        yaw, s, t = fit_2d(S[use], D[use], allow_scale and use.sum() >= 3)
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R = np.array([[c, -sn], [sn, c]])
        res = np.linalg.norm(S @ R.T * s + t - D, axis=1)
        if use.sum() >= 3:
            i = int(np.argmax(np.where(use, res, -1)))
            med = float(np.median(res[use]))
            if res[i] > max(drop_k * med, drop_min_m):
                use[i] = False
                dropped.append(names[i])
                continue
        break
    G = rot_z(yaw)
    G[:3, :3] *= s
    G[:2, 3] = t
    # height: old building floor = 0 (y-down floor y=0) -> mean room floor_z
    G[2, 3] = float(np.mean([p[3] for p, u in zip(pairs, use) if u]))
    rec = {"how": "rooms" if use.sum() >= 2 else "rooms_shift_only", "n": int(use.sum()), "yaw_deg": round(yaw, 3),
           "scale": round(s, 5), "shift": [round(float(v), 4) for v in G[:3, 3]],
           "resid_m": {n: round(float(r), 3) for n, r in zip(names, res)}, "dropped": dropped,
           "rms_m": round(float(np.sqrt(np.mean(res[use] ** 2))), 3)}
    if use.sum() < 2:
        rec["note"] = "one room only: shift only, orientation unknown. Pick a second room to fix orientation"
    return G, rec


def convert_layout(d: dict, mats: dict[str, np.ndarray], *, has_plan: bool, axes_mode: str = "auto",
                   to_plan_mode: str = "auto", plan=None, rooms_of=None, cameras_of=None,
                   log=lambda m: None) -> tuple[dict[str, np.ndarray], dict]:
    """layout_v4 matrices {section: M_v4} -> {section: G AX M_v4}. rooms_of(section) -> captured room ids (manual only),
    cameras_of(section) -> camera centers in model coordinates (N,3) or None. Record dict (layout.json "layout_input")."""
    up = up_axis(d)
    conv = axes_mode == "z_up" or (axes_mode == "auto" and has_plan)
    rec: dict = {"format": "layout_v4", "up_axis": up, "axes_mode": axes_mode}
    if conv and up in ("-y", "y"):
        AX = axes_matrix(up)
        rec["axes_applied"] = f"{up} -> z (x=X, y={'Z' if up == '-y' else '-Z'}, z={'-Y' if up == '-y' else 'Y'})"
    else:
        AX = np.eye(4)
        rec["axes_applied"] = None
        if conv and up is None:
            rec["axes_note"] = "up axis unknown (no _convention/up_axis), unchanged"
    out = {n: AX @ M for n, M in mats.items()}
    if not conv:
        return out, rec
    G, grec = to_plan_given(d)
    if G is None and to_plan_mode == "auto" and plan is not None and rooms_of is not None and cameras_of is not None:
        pairs = []
        for n, M in out.items():
            ids = rooms_of(n) or []
            rc = rooms_centroid(plan, ids) if ids else None
            C = cameras_of(n)
            if rc is None or C is None or not len(C):
                continue
            Cb = np.asarray(C, float) @ M[:3, :3].T + M[:3, 3]
            pairs.append((n, Cb.mean(0), rc[0], rc[1]))
        G, grec = fit_to_plan_rooms(pairs)
        if G is not None:
            log(f"old layout to plan: {grec['n']} captured rooms, yaw {grec['yaw_deg']} deg, shift {grec['shift'][:2]} "
                f"(room center RMS {grec['rms_m']} m)" + (f", dropped {grec['dropped']}" if grec['dropped'] else ""))
    if G is None:
        grec = {**grec, "how": grec.get("how", "none"), "applied": False}
        if not grec.get("reason"):
            grec["reason"] = "no to_plan" + (" (merge.layout_to_plan off)" if to_plan_mode == "off" else "")
        rec["to_plan"] = grec
        return out, rec
    rec["to_plan"] = {**grec, "applied": True, "matrix_4x4": [[round(float(v), 8) for v in r] for r in G]}
    return {n: G @ M for n, M in out.items()}, rec


# ---------------------------------------------------------------- room hint placement
def _seg_dist(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Points (N,2) -> nearest distance (N,) to segments (K,2,2)."""
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best = np.full(len(P), np.inf)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        d = np.linalg.norm(P - (A[k] + t[:, None] * AB[k]), axis=1)
        best = np.minimum(best, d)
    return best


def _seg_nearest(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best, Q = np.full(len(P), np.inf), np.zeros_like(P)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        q = A[k] + t[:, None] * AB[k]
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m], Q[m] = d[m], q[m]
    return Q


def manhattan_angle(xy: np.ndarray, cell: float = 0.05) -> float:
    """Dominant direction (0..90 deg) of horizontal points: the angle where the rotated x/y histograms are sharpest."""
    xy = np.asarray(xy, float)
    if len(xy) < 10:
        return 0.0
    # a few stray far points would make the histograms as long as their distance (review 12-19: one point 1e7 away
    # took 140 s and 4 GB): keep the central 98 %
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    xy = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
    if len(xy) < 10:
        return 0.0
    xy = xy - xy.mean(0)
    best, ba = -1.0, 0.0
    for a in np.arange(0.0, 90.0, 1.0):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    # refine within a 1-degree bin
    for a in np.arange(ba - 1.0, ba + 1.0, 0.1):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    return float(ba % 90.0)


def room_segments(plan, ids) -> np.ndarray:
    segs = []
    for r in plan.rooms:
        if r.id in set(ids):
            F = np.asarray(r.floor, float)[:, :2]
            segs += [(F[i], F[(i + 1) % len(F)]) for i in range(len(F))]
    return np.array(segs, float).reshape(-1, 2, 2)


# ---------------------------------------------------------------- search over the plan
UNCLEAR = 0.05          # another placement within this score of the best one: not certain (experiments/plan_turn)
SIZES = (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35)     # when the size is a guess
SIZE_COST = 0.2         # score lost per e-fold away from the guessed size of a section alone
POOR_FIT = 0.5          # fewer wall points on plan walls than this: not certain (added after SlugTrails E2_2 f; right ones in experiments/plan_turn had 0.54 or more)
VOTE_SIZES = tuple(round(float(v), 3) for v in np.exp(np.arange(-9, 9) * 0.04))      # 0.70 to 1.38: sizes the sections of a floor vote on
NEAR_SIZE = (0.94, 0.97, 1.0, 1.03, 1.06)        # and what each may still differ from the common one
STEP = 0.3              # m between the positions tried first


class _PlanGrid:
    """Look-up maps of a plan: distance to the nearest wall of any room, and per set of rooms whether a place is inside."""

    def __init__(self, plan, room_sets: list[set[str]]):
        from scipy.ndimage import distance_transform_edt

        from .walls.planes import in_polygon
        P = np.concatenate([np.asarray(r.floor, float)[:, :2] for r in plan.rooms])
        self.lo = P.min(0) - 3.0
        ext = P.max(0) + 3.0 - self.lo
        self.cell = max(0.05, float(ext.max()) / 3000)
        nx, ny = np.ceil(ext / self.cell).astype(int) + 1
        free = np.ones((ny, nx), bool)
        for a, b in room_segments(plan, [r.id for r in plan.rooms]):
            t = np.linspace(0, 1, int(np.linalg.norm(b - a) / self.cell * 2) + 2)[:, None]
            i = self._cells(a + (b - a) * t)
            free[i[:, 1], i[:, 0]] = False
        self.dist = np.minimum(distance_transform_edt(free) * self.cell, 5.0).astype(np.float32)
        self.inside = []
        for ids in room_sets:
            m = np.zeros((ny, nx), bool)
            for r in plan.rooms:
                if r.id in ids:
                    F = np.asarray(r.floor, float)[:, :2]
                    i0, i1 = self._cells(F.min(0) - 0.2), self._cells(F.max(0) + 0.2) + 1
                    gx, gy = (g.ravel() for g in np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1])))
                    k = in_polygon(self.lo[0] + gx * self.cell, self.lo[1] + gy * self.cell, r.floor, 0.1)
                    m[gy[k], gx[k]] = True
            self.inside.append(m)

    def _cells(self, P):
        return np.floor((P - self.lo) / self.cell + 0.5).astype(np.int64)

    def at(self, grid, P, outside):
        """Value of a map at the places P (..., 2); `outside` beyond its edge."""
        i = self._cells(P)
        ok = np.all((i >= 0) & (i < (grid.shape[1], grid.shape[0])), axis=-1)
        i = np.where(ok[..., None], i, 0)
        return np.where(ok, grid[i[..., 1], i[..., 0]], outside)


def plan_search(parts: list[tuple[np.ndarray, np.ndarray, list[str]]], plan, sizes=SIZES, *, tol: float = 0.15,
                bonus=None, size_cost: float = 0.0) -> list[dict]:
    """Placements of one level frame (metres, up to the sizes tried) on the plan, best first, each more than 1.5 m
    (median camera) or 15 degrees from the better ones. parts: [(cameras (N, 2), wall-band points (M, 2), captured room
    ids)], at least one with rooms. bonus: cameras on the plan (list per part with rooms) -> number added to the score.
    -> [{"A": 2x2, "t": 2, "yaw", "size", "fit", "inside" (per part with rooms), "score"}]"""
    rng = np.random.default_rng(0)

    def some(P, n):
        return P[rng.choice(len(P), min(len(P), n), replace=False)]

    def even(C, n):
        return C[np.linspace(0, len(C) - 1, min(len(C), n)).astype(int)]
    known = [(np.asarray(C, float), set(ids)) for C, _, ids in parts if len(ids) and len(C)]
    g = _PlanGrid(plan, [ids for _, ids in known])
    mid = np.concatenate([even(C, 300) for C, _ in known]).mean(0)          # turned and scaled about the middle camera
    cams = [even(C, 300) - mid for C, _ in known]
    walls = np.concatenate([some(np.asarray(X, float), 2000) for _, X, _ in parts if len(X)]) - mid
    own = [r for r in plan.rooms if any(r.id in ids for _, ids in known)]
    segs = room_segments(plan, [r.id for r in own])
    e = segs[:, 1] - segs[:, 0]
    k = int(np.argmax(np.linalg.norm(e, axis=1)))
    base = math.degrees(math.atan2(e[k, 1], e[k, 0])) - manhattan_angle(walls)

    def score(yaw, s, m, P):
        A = s * rot_z(yaw)[:2, :2]
        fit = float((g.at(g.dist, P @ A.T + m, 9.0) < tol).mean())
        ins = [float(g.at(k, C @ A.T + m, False).mean()) for k, C in zip(g.inside, cams)]
        return fit - 1 + float(np.mean(ins)) - size_cost * abs(math.log(s)), fit, ins

    def differs(a, b):
        if abs((a[1] - b[1] + 180) % 360 - 180) > 15:
            return True
        D = a[2] * rot_z(a[1])[:2, :2] - b[2] * rot_z(b[1])[:2, :2]
        return float(np.median(np.linalg.norm(np.concatenate(cams) @ D.T + a[3] - b[3], axis=1))) > 1.5

    # every position on a grid that keeps the cameras in their rooms, a few hundred points each
    F = np.concatenate([np.asarray(r.floor, float)[:, :2] for r in own])
    lo, hi = F.min(0), F.max(0)
    step = max(STEP, float((hi - lo).max()) / 400)
    G = np.stack(np.meshgrid(*(np.arange(a, b + step, step) for a, b in zip(lo, hi))), -1).reshape(-1, 2)
    few, fewc = some(walls, 250), [even(C, 40) for C in cams]
    start = []
    for q in range(4):
        found = []
        for s in sizes:
            A = s * rot_z(base + 90 * q)[:2, :2]
            ins = np.zeros(len(G))
            for m, C in zip(g.inside, fewc):
                for x in C @ A.T:
                    ins += g.at(m, G + x, False) / len(C) / len(cams)
            i = np.flatnonzero(ins >= ins.max() - 0.4)          # a room video may start and end in the corridor
            i = i[np.argsort(-ins[i], kind="stable")[:4000]]
            fit = np.zeros(len(i))
            for x in few @ A.T:
                fit += g.at(g.dist, G[i] + x, 9.0) < tol + 0.1
            sc = fit / len(few) - 1 + ins[i] - size_cost * abs(math.log(s))
            found += [(float(sc[j]), base + 90 * q, s, G[i[j]]) for j in np.argsort(-sc, kind="stable")[:40]]
        found.sort(key=lambda c: -c[0])
        best = []
        for c in found:
            if all(differs(c, o) or abs(c[2] / o[2] - 1) > 0.08 for o in best):
                best.append(c)
            if len(best) == 6:
                break
        start += best

    def climb(yaw, s, m, P, steps):
        """Small steps in position, turn and size while the score grows."""
        sc = score(yaw, s, m, P)[0]
        for d in steps:
            moves = [(0, 0, (d, 0)), (0, 0, (-d, 0)), (0, 0, (0, d)), (0, 0, (0, -d)), (4 * d, 0, (0, 0)), (-4 * d, 0, (0, 0))]
            if len(sizes) > 1:
                moves += [(0, d / 5, (0, 0)), (0, -d / 5, (0, 0))]
            for _ in range(12):
                grew = False
                for dy, ds, dm in moves:
                    s1 = s * (1 + ds)
                    if ds and not min(sizes) * 0.97 <= s1 <= max(sizes) * 1.03:
                        continue
                    v = score(yaw + dy, s1, m + dm, P)[0]
                    if v > sc + 1e-6:
                        sc, yaw, s, m, grew = v, yaw + dy, s1, m + np.array(dm), True
                if not grew:
                    break
        return yaw, s, m

    def judged(yaw, s, m):
        sc, fit, ins = score(yaw, s, m, walls)
        A = s * rot_z(yaw)[:2, :2]
        t = m - A @ mid
        sc += bonus([C @ A.T + m for C in cams]) if bonus else 0.0
        return sc, yaw, s, m, {"A": A, "t": t, "yaw": yaw % 360.0, "size": s, "fit": fit, "inside": ins, "score": sc}

    P = some(walls, 700)
    out = sorted((judged(*climb(yaw, s, m, P, (0.3, 0.15, 0.08, 0.04))) for _, yaw, s, m in start), key=lambda c: -c[0])
    uniq = []
    for c in out:
        if all(differs(c, o) for o in uniq):
            uniq.append(c)
    # the likely ones once more with all points
    uniq[:4] = [judged(*climb(*c[1:4], walls, (0.08, 0.04, 0.02, 0.01))) for c in uniq[:4]]
    uniq.sort(key=lambda c: -c[0])
    return [c[4] for c in uniq]


def rivals(found: list[dict], where: list[str]) -> list[str]:
    """The placements of plan_search that fit nearly as well as the best one, in words. where: rooms of each."""
    b, out = found[0], []
    for c, w in list(zip(found, where))[1:]:
        if c["score"] < b["score"] - UNCLEAR:
            continue
        turn = round(((c["yaw"] - b["yaw"] + 180) % 360 - 180) / 90) * 90 % 360
        what = f"turned {turn} degrees" if turn else "moved along"
        out.append(what + (f" (in {w})" if w and w != where[0] else ""))
    return list(dict.fromkeys(out))


def _rooms_with(C: np.ndarray, rooms) -> str:
    """Names of the rooms that hold at least a fifth of the cameras."""
    from .walls.planes import in_polygon
    return " + ".join(r.name or r.id for r in rooms if in_polygon(C[:, 0], C[:, 1], r.floor, 0.1).mean() >= 0.2)


def room_hint(C: np.ndarray, R_wc: np.ndarray, X: np.ndarray, plan, ids: list[str], *, h_cam: float = 1.4,
              track_len: np.ndarray | None = None, level: bool = True, scale: float | None = None,
              size_free: bool | tuple = False, band=(0.4, 1.9), tol: float = 0.15, door_bonus: float = 0.15,
              corridor_bonus: float = 0.3, corridor_ids: list[str] | None = None) -> tuple[np.ndarray | None, dict]:
    """Model-coordinate camera centers C (N,3, capture order), R_wc (N,3,3), points X (M,3)
    -> plan-coordinate 4x4 (similarity) and record.
    If scale is given, it is not measured from camera height (e.g. LingBot scale already known).
    size_free: the size is a guess (assumed camera height), so the plan may change it (SIZES, or the ones given).
    If the room's doors are not in the floor plan (12-07 final_v2: all 4 rooms tied with their 180° candidates),
    candidates whose first/last 5% of cameras fall in a corridor (corridor_ids, else rooms whose name contains '복도'
    (Korean for "corridor") or whose id starts with 'corr') get corridor_bonus x (fraction of ends inside)
    (room videos enter from and exit to the corridor)."""
    from .colmap import pair_verify, scale_cue
    rc = rooms_centroid(plan, ids)
    segs = room_segments(plan, ids)
    if rc is None or not len(segs):
        return None, {"applied": False, "reason": f"captured rooms {ids} not in the floor plan"}
    C, X = np.asarray(C, float), np.asarray(X, float)
    if len(C) < 5:
        return None, {"applied": False, "reason": f"{len(C)} cameras"}
    Q = pair_verify.level_rotation(np.asarray(R_wc, float), C) if level else np.eye(3)
    Cl, Xl = C @ Q.T, X @ Q.T
    rec: dict = {"rooms": list(ids), "level": bool(level)}
    if scale is None:
        meas = scale_cue.measure_floor_any_unit(Cl, Xl, track_len, h_cam)
        if meas.get("ok") and meas.get("cam_height", 0) > 0:
            s = h_cam / float(meas["cam_height"])
            floor = float(meas["floor_z"])
            rec["scale_from"] = f"camera height {meas['cam_height']:.3f} (model units) = {h_cam} m"
            if meas.get("unsure"):
                rec["size_unsure"] = meas["unsure"]
        elif meas.get("unit_guess_from") == "lowest points":
            s = float(meas["unit_guess"])
            floor = float(np.median(Cl[:, 2])) - h_cam / s
            rec["scale_from"] = f"camera height above the lowest points ({meas.get('reason', '')})"
        else:
            s, floor = 1.0, float(np.median(Cl[:, 2])) - h_cam
            rec["scale_from"] = f"camera height not measured ({meas.get('reason', '')}), assuming 1 unit = 1 m"
    else:
        s, floor = float(scale), float(np.median(Cl[:, 2])) - h_cam / float(scale)
        rec["scale_from"] = "given"
    rec["scale"] = round(s, 5)
    fz = rc[1]
    Cm = (Cl - [0, 0, floor]) * s
    Xm = (Xl - [0, 0, floor]) * s
    wall = Xm[(Xm[:, 2] > band[0]) & (Xm[:, 2] < band[1])][:, :2]
    if len(wall) > 20000:
        wall = wall[np.random.default_rng(0).choice(len(wall), 20000, replace=False)]
    if len(wall) < 30:
        return None, {**rec, "applied": False, "reason": f"{len(wall)} wall-band points, orientation undetermined"}
    doors = [np.asarray(d.center[:2], float) for d in plan.doors if set(d.rooms) & set(ids)]
    from .walls.planes import in_polygon
    rooms = [r for r in plan.rooms if r.id in set(ids)]
    if corridor_ids is None:
        def corridor(r):                # "복도" = corridor (Korean plan data)
            return ("복도" in (r.name or "") or "corridor" in (r.name or "").lower() or r.id.lower().startswith("corr")
                    or room_aspect(r) >= 2.5)
        # videos of a corridor do not start and end in another one: no bonus then
        corridor_ids = [] if any(corridor(r) for r in rooms) else [r.id for r in plan.rooms if corridor(r)]
    corrs = [r for r in plan.rooms if r.id in set(corridor_ids) and r.id not in set(ids)]
    k5 = max(1, len(Cm) // 20)

    def ends(Cp):
        return np.array([Cp[:k5].mean(0), Cp[-k5:].mean(0)])

    def bonuses(Cp):
        """(door bonus, whether the start and the end lie in a corridor, corridor bonus)"""
        if doors:
            return door_bonus * math.exp(-min(float(np.linalg.norm(e - dc)) for e in ends(Cp) for dc in doors)), [], 0.0
        inc = [any(in_polygon(e[:1], e[1:], r.floor, 0.3)[0] for r in corrs) for e in ends(Cp)] if corrs else []
        return 0.0, inc, corridor_bonus * float(np.mean(inc)) if inc else 0.0

    def bonus(cams):
        d, _, c = bonuses(cams[0])
        return d + c
    found = plan_search([(Cm[:, :2], wall, list(ids))], plan, (size_free if isinstance(size_free, tuple) else SIZES) if size_free else (1.0,), tol=tol, bonus=bonus, size_cost=SIZE_COST)
    at = [Cm[:, :2] @ f["A"].T + f["t"] for f in found]
    where = [_rooms_with(Cp, rooms) for Cp in at]
    cands = []
    for f, Cp, w in zip(found[:4], at, where):
        d, inc, c = bonuses(Cp)
        cands.append({"yaw_deg": round(f["yaw"], 2), "rooms": w, "size": round(f["size"], 3), "fit": round(f["fit"], 4),
                      "cameras_outside": round(1 - f["inside"][0], 4), "door_bonus": round(d, 4), "corridor_ends": inc,
                      "corridor_bonus": round(c, 4), "score": round(f["score"], 4),
                      "shift": [round(float(v), 4) for v in f["t"]]})
    b = found[0]
    s *= b["size"]
    M = np.eye(4)
    R3 = rot_z(b["yaw"])[:3, :3]
    M[:3, :3] = s * R3 @ Q
    M[:3, 3] = np.r_[b["t"], 0.0] + [0, 0, fz - floor * s]
    other = rivals(found, where)
    if b["fit"] < POOR_FIT:
        rec["poor_fit"] = True
    rec.update(applied=True, scale=round(s, 5), wall_points=int(len(wall)), yaw_deg=cands[0]["yaw_deg"], fit=cands[0]["fit"],
               cameras_outside=cands[0]["cameras_outside"], ambiguous=bool(other), other=other, candidates=cands)
    if size_free:
        rec["size_from_plan"] = round(b["size"], 3)
    return M, rec


def room_hint_model(model, plan, ids, h_cam: float = 1.4, level: bool = True, scale: float | None = None,
                    size_free: bool | tuple = False):
    """room_hint from a cmodel.Model."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    R = np.array([im.R.T for im in ims]).reshape(-1, 3, 3)
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]).reshape(-1, 3)
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return room_hint(C, R, X, plan, ids, h_cam=h_cam, track_len=tl, level=level, scale=scale, size_free=size_free)


# ---------------------------------------------------------------- a group of sections joined by images -> plan
GROUP_SCALES = (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5)


def common_size(units: list[list[tuple[np.ndarray, np.ndarray, list[str]]]], plan) -> tuple[float | None, dict]:
    """One size for all sections of a floor whose size is the same guess (one person, one camera height), voted by all of
    them. One section often fits the plan nearly as well at the wrong size and another place; which size suits all of them
    is far clearer (SlugTrails: both floors within 2%, experiments/slugtrails).
    units: one per section, as parts of plan_search in a level frame (metres).
    -> (factor on the guessed size or None, record). Needs 3 units; None too if the vote hangs on a single unit."""
    units = [u for u in units if any(len(C) and len(ids) for C, _, ids in u) and sum(len(X) for _, X, _ in u) >= 30]
    if len(units) < 3:
        return None, {"applied": False, "reason": f"{len(units)} sections (3 needed)"}
    V = np.array([[plan_search(u, plan, (s,), size_cost=SIZE_COST)[0]["score"] for s in VOTE_SIZES] for u in units])
    def best(v):
        return VOTE_SIZES[int(v.sum(0).argmax())]
    s, less = best(V), [best(np.delete(V, i, 0)) for i in range(len(V))]
    rec = {"units": len(units), "size": s, "without_one": less, "score": [round(float(v), 3) for v in V.mean(0)]}
    if max(abs(math.log(x / s)) for x in less) > 0.09:
        return None, {**rec, "applied": False, "reason": "one section alone decides it"}
    return s, {**rec, "applied": True}


def group_to_plan(parts: list[tuple[str, np.ndarray, np.ndarray, list[str]]], plan, *, sizes=GROUP_SCALES,
                  tol: float = 0.15, size_cost: float = SIZE_COST) -> tuple[np.ndarray | None, dict]:
    """One similarity for sections whose relative placement is known from images. A room alone fits its polygon at 180
    degrees almost as well and says little about its size; several captured rooms at once leave one answer (12-23).
    parts: [(section, cameras (N, 3), points (M, 3), captured room ids)] in the common level frame (metres, floor z = 0).
    -> (4x4 frame -> plan, record). Score = points on plan walls - cameras outside their own captured rooms."""
    known = [(n, np.asarray(C, float)[:, :2], [r for r in plan.rooms if r.id in set(ids)]) for n, C, _, ids in parts if ids and len(C)]
    known = [k for k in known if k[2]]
    if not known:
        return None, {"applied": False, "reason": "no section with a captured room of the floor plan"}
    ids = {n: [r.id for r in rs] for n, _, rs in known}
    W = []
    for n, C, X, _ in parts:
        X = np.asarray(X, float).reshape(-1, 3)
        W.append((np.asarray(C, float).reshape(-1, 3)[:, :2], X[(X[:, 2] > 0.4) & (X[:, 2] < 1.9)][:, :2], ids.get(n, [])))
    if sum(len(X) for _, X, _ in W) < 30:
        return None, {"applied": False, "reason": f"{sum(len(X) for _, X, _ in W)} wall-band points"}
    found = plan_search(W, plan, sizes, tol=tol, size_cost=size_cost)
    b = found[0]
    M = np.eye(4)
    M[:2, :2] = b["A"]
    M[2, 2] = b["size"]
    M[:3, 3] = [*b["t"], float(np.mean([r.floor_z for _, _, rs in known for r in rs]))]
    every = list({r.id: r for _, _, rs in known for r in rs}.values())
    cams = np.concatenate([C for _, C, _ in known])
    other = rivals(found, [_rooms_with(cams @ f["A"].T + f["t"], every) for f in found])
    return M, {"applied": True, "sections": [p[0] for p in parts], "yaw_deg": round(b["yaw"], 2), "scale": round(b["size"], 4),
               "shift": [round(float(v), 3) for v in b["t"]], "fit": round(b["fit"], 3), "score": round(b["score"], 3),
               "in_room": {n: round(i, 3) for (n, _, _), i in zip(known, b["inside"])},
               "ambiguous": bool(other), "other": other,
               "candidates": [{"yaw_deg": round(f["yaw"], 2), "score": round(f["score"], 3)} for f in found[1:4]]}
