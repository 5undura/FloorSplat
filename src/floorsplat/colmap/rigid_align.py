"""Similarity between two sections from image matches, each section kept rigid (used by seam_register.align_pair).

Why: image_registrator attaches the images of B one after another. When the first ones see little of A their pose is
off (10 deg, 0.5 m on a public flat sequence), the next ones attach to points made from them, and the whole section
bends away although 125 of 150 images "registered". But the poses inside B are already known from B's own registration.
Here both sections get their own 3D points (point_triangulator with fixed poses) and all A-B matches vote at once for
the one similarity that carries B's points onto A's: 7 numbers from hundreds of matches, nothing to drift.

1 pairs    every A-B match whose two features both have a 3D point in their own section -> (X_A, X_B). Image pairs that
           share only one small thing (an exit sign) are left out: MIN_SPAN
2 RANSAC   3 matches of one image pair -> similarity. Score = matches that reproject within max_err (radians x focal)
           in both directions: B's point in the A image and A's point in the B image
3 refine   least squares on the reprojection errors of the agreeing matches (robust), agreeing set taken again
4 rival    the best score among similarities that put B somewhere else: look-alike places show up here
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from . import model as cmodel

MAX_ERR = 0.012          # reprojection tolerance / focal (7 px at f = 580; the sections' own errors add up here)
TRIES = 6000             # RANSAC similarities
MIN_PAIR = 6             # matches with 3D points an image pair needs to propose a similarity
SCALE_RANGE = (0.25, 4.0)
RIVAL_M, RIVAL_DEG = 0.75, 20.0
MAX_REFINE = 600         # matches used per least squares (evenly picked)
RESID_DEPTH = 5.0        # m: resid_cm of a match farther away is given as if it were this far (the misfit is an angle)
MIN_SPAN = 0.03          # matches of an image pair spread over less than this x focal (32 px at f = 1080) = one small thing
MAX_ID = 2147483647


def linked_images(db: Path, A: set[int], B: set[int]) -> set[str]:
    """Names of the images in B with verified matches (>= MIN_PAIR) to an image in A."""
    with closing(sqlite3.connect(str(db))) as c:
        try:
            pairs = c.execute("SELECT pair_id FROM two_view_geometries WHERE rows >= ?", (MIN_PAIR,)).fetchall()
        except sqlite3.OperationalError:                      # no matching was run
            return set()
        hit = set()
        for (pid,) in pairs:
            i2 = pid % MAX_ID
            i1 = (pid - i2) // MAX_ID
            hit |= ({i1} if i1 in B and i2 in A else set()) | ({i2} if i2 in B and i1 in A else set())
        return {n for i, n in c.execute("SELECT image_id, name FROM images") if i in hit}


def correspondences(db: Path, A: cmodel.Model, B: cmodel.Model) -> dict:
    """Verified matches between images of A and of B (image ids of the DB) whose features have 3D points in both."""
    ia, ib = {i: im for i, im in A.images.items() if len(im.pid)}, {i: im for i, im in B.images.items() if len(im.pid)}
    out = {k: [] for k in ("a", "b", "pa", "pb", "xa", "xb")}
    with closing(sqlite3.connect(str(db))) as c:
        try:
            rows = c.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?", (MIN_PAIR,)).fetchall()
        except sqlite3.OperationalError:                      # no matching was run
            rows = []
        for pid, n, data in rows:
            i2 = pid % MAX_ID
            i1 = (pid - i2) // MAX_ID
            if data is None or not ((i1 in ia and i2 in ib) or (i1 in ib and i2 in ia)):
                continue
            m = np.frombuffer(data, np.uint32).reshape(n, 2).astype(np.int64)
            a, b, m = (i1, i2, m) if i1 in ia else (i2, i1, m[:, ::-1])
            pa, pb = ia[a].pid[m[:, 0]], ib[b].pid[m[:, 1]]
            ok = (pa >= 0) & (pb >= 0) & (pa < 2 ** 62) & (pb < 2 ** 62)
            if ok.any():
                out["a"].append(np.full(ok.sum(), a)); out["b"].append(np.full(ok.sum(), b))
                out["pa"].append(pa[ok]); out["pb"].append(pb[ok])
                out["xa"].append(ia[a].xy[m[ok, 0]]); out["xb"].append(ib[b].xy[m[ok, 1]])
    if not out["a"]:
        return {}
    d = {k: np.concatenate(v) for k, v in out.items()}
    d["XA"] = np.array([A.points[int(p)].xyz for p in d["pa"]])
    d["XB"] = np.array([B.points[int(p)].xyz for p in d["pb"]])
    for t, m in (("a", A), ("b", B)):
        ids, inv = np.unique(d[t], return_inverse=True)
        R = np.array([m.images[int(i)].R for i in ids])[inv]
        tv = np.array([m.images[int(i)].t for i in ids])[inv]
        K = np.array([_k(m.cameras[m.images[int(i)].camera_id]) for i in ids])[inv]
        d["R" + t], d["t" + t] = R, tv
        d["n" + t] = (d["x" + t] - K[:, 2:]) / K[:, :2]           # normalized image coordinates
    return d


def _k(cam: cmodel.Camera) -> np.ndarray:
    p = np.asarray(cam.params, float)
    return p[[0, 0, 1, 2]] if cam.model in (0, 2, 3, 8, 9) else p[:4]


def umeyama(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched similarity Y = s R X + t. X, Y (..., n, 3) -> s (...), R (..., 3, 3), t (..., 3)."""
    mx, my = X.mean(-2, keepdims=True), Y.mean(-2, keepdims=True)
    x, y = X - mx, Y - my
    U, D, Vt = np.linalg.svd(np.swapaxes(y, -1, -2) @ x)
    sg = np.ones(D.shape)
    sg[..., 2] = np.sign(np.linalg.det(U @ Vt))
    R = (U * sg[..., None, :]) @ Vt
    s = (D * sg).sum(-1) / np.maximum((x * x).sum((-1, -2)), 1e-12)
    return s, R, my[..., 0, :] - s[..., None] * np.einsum("...ij,...j->...i", R, mx[..., 0, :])


def errors(d: dict, s, R, t) -> np.ndarray:
    """Larger of the two reprojection errors (normalized) per match, for one similarity. Behind a camera = inf."""
    ea = _proj(np.einsum("ij,nj->ni", s * R, d["XB"]) + t, d["Ra"], d["ta"]) - d["na"]
    eb = _proj(((d["XA"] - t) @ R) / s, d["Rb"], d["tb"]) - d["nb"]
    return np.maximum(np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1))


def _proj(X, R, t):
    Y = np.einsum("nij,nj->ni", R, X) + t
    z = np.where(Y[:, 2] > 1e-9, Y[:, 2], np.nan)
    return np.nan_to_num(Y[:, :2] / z[:, None], nan=np.inf)


def _votes(d: dict, inl: np.ndarray) -> int:
    """Agreeing matches counted once per 3D point of A and of B (one spot seen in many image pairs = one vote)."""
    return 0 if not inl.any() else min(len(np.unique(d["pa"][inl])), len(np.unique(d["pb"][inl])))


def _resid(d, s, R, t, inl, m_per_a) -> dict:
    """Distances (cm) between B's points carried to A and their matches; across the view, depth noise is not a misfit.
    Depth capped: 3 px on the far end of a 25 m corridor is 8 cm, and right placements were refused for it."""
    if not inl.any():
        return {"rms": 0.0, "median": 0.0, "max": 0.0}
    zb = (np.einsum("nij,nj->ni", d["Ra"][inl], d["XB"][inl] @ (s * R).T + t) + d["ta"][inl])[:, 2]
    e = errors({k: v[inl] for k, v in d.items()}, s, R, t) * np.minimum(zb * m_per_a, RESID_DEPTH) * 100
    return {"rms": round(float(np.sqrt(np.mean(e ** 2))), 2), "median": round(float(np.median(e)), 2), "max": round(float(e.max()), 2)}


def _refine(d, s, R, t, tol, rounds=4, max_n=MAX_REFINE):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Ro
    for k in range(rounds):
        inl = errors(d, s, R, t) < tol * (2 if k == 0 else 1)
        if inl.sum() < 6:
            break
        use = np.flatnonzero(inl)
        use = use[np.unique(np.linspace(0, len(use) - 1, max_n).astype(int))] if len(use) > max_n else use
        q = {k2: v[use] for k2, v in d.items()}
        c = q["XB"].mean(0)                                   # rotate about the matches: well conditioned

        def res(p, q=q, c=c, s=s, R=R, t=t):
            s2, R2 = s * np.exp(p[0]), Ro.from_rotvec(p[1:4]).as_matrix() @ R
            t2 = s * R @ c + t + p[4:] - s2 * R2 @ c
            ea = _proj(q["XB"] @ (s2 * R2).T + t2, q["Ra"], q["ta"]) - q["na"]
            eb = _proj(((q["XA"] - t2) @ R2) / s2, q["Rb"], q["tb"]) - q["nb"]
            return np.clip(np.r_[ea.ravel(), eb.ravel()], -1, 1)
        p = least_squares(res, np.zeros(7), loss="soft_l1", f_scale=tol / 3, max_nfev=30).x
        s2, R2 = s * np.exp(p[0]), Ro.from_rotvec(p[1:4]).as_matrix() @ R
        s, R, t = s2, R2, s * R @ c + t + p[4:] - s2 * R2 @ c
    return s, R, t


def spans(d: dict) -> np.ndarray:
    """Per match: how far the matches of its image pair spread in the image (std over both axes, x focal), the smaller of
    the two images."""
    _, inv, n = np.unique(d["a"] * MAX_ID + d["b"], return_inverse=True, return_counts=True)
    out = np.full(len(n), np.inf)
    for t in ("na", "nb"):
        x = d[t] - np.stack([np.bincount(inv, d[t][:, k]) / n for k in (0, 1)], 1)[inv]
        xx, yy, xy = (np.bincount(inv, x[:, i] * x[:, j]) / n for i, j in ((0, 0), (1, 1), (0, 1)))
        out = np.minimum(out, np.maximum(xx * yy - xy ** 2, 0) ** 0.25)
    return out[inv]


def align(d: dict, CB: np.ndarray, m_per_a: float = 1.0, tol: float = MAX_ERR, tries: int = TRIES,
          seed: int = 0) -> tuple[np.ndarray | None, dict]:
    """d = correspondences(), CB = B camera centres (B units), m_per_a = metres per A unit. -> (4x4 B -> A or None, record)."""
    if not d:
        return None, {"reason": "no matches with 3D points in both sections"}
    # image pairs that share one small thing do not vote: an exit sign looks the same on every floor, and one put a
    # corridor onto another floor (experiments/corridor)
    wide = spans(d) >= MIN_SPAN
    if not wide.any():
        return None, {"matches": len(wide), "small": len(wide), "reason": "images share only small things (a sign, a lamp)"}
    n_all, d = len(wide), {k: v[wide] for k, v in d.items()}
    key = d["a"] * MAX_ID + d["b"]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    rec = {"matches": int(len(key)), "pairs": int((cnt >= MIN_PAIR).sum()), "small": n_all - len(key)}
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    big = np.flatnonzero(cnt >= MIN_PAIR)
    if not len(big):
        return None, {**rec, "reason": f"no image pair with {MIN_PAIR} matches that have 3D points"}
    rng = np.random.default_rng(seed)
    w = np.sqrt(cnt[big])
    g = rng.choice(big, tries, p=w / w.sum())
    pick = order[start[g][:, None] + np.floor(rng.random((tries, 3)) * cnt[g][:, None]).astype(int)]
    pick = pick[(pick[:, 0] != pick[:, 1]) & (pick[:, 1] != pick[:, 2]) & (pick[:, 0] != pick[:, 2])]
    s, R, t = umeyama(d["XB"][pick], d["XA"][pick])
    ok = np.isfinite(s) & (s > SCALE_RANGE[0] * np.median(s)) & (s < SCALE_RANGE[1] * np.median(s))
    # cheap test first: the three points themselves, then a sample of all matches
    fit = np.linalg.norm(s[:, None, None] * np.einsum("nij,nkj->nki", R, d["XB"][pick]) + t[:, None] - d["XA"][pick], axis=2).max(1)
    size = np.linalg.norm(d["XA"][pick] - d["XA"][pick].mean(1, keepdims=True), axis=2).max(1)
    hyp = np.flatnonzero(ok & (fit < 0.2 * size))
    some = rng.permutation(len(key))[:1500]                   # one draw for all fields: drawn per field, no row belonged together
    sub = {k: v[some] for k, v in d.items()}
    n1 = np.array([(errors(sub, s[h], R[h], t[h]) < 2 * tol).sum() for h in hyp])
    cand = []
    for h in hyp[np.argsort(-n1, kind="stable")][:60]:
        cand.append((_votes(d, errors(d, s[h], R[h], t[h]) < 2 * tol), h))
    cand.sort(key=lambda c: -c[0])
    def elsewhere(o, p):
        P, Q = p[1] * CB @ p[2].T + p[3], o[1] * CB @ o[2].T + o[3]
        ang = np.degrees(np.arccos(np.clip((np.trace(p[2] @ o[2].T) - 1) / 2, -1, 1)))
        return float(np.median(np.linalg.norm(P - Q, axis=1))) * m_per_a > RIVAL_M or ang > RIVAL_DEG
    # up to 3 starts per place, up to 6 places: refining 60 copies of the same answer is what takes the time
    places: list[list[tuple]] = []
    for v, h in cand:
        o = (v, s[h], R[h], t[h])
        for g in places:
            if not elsewhere(o, g[0]):
                g.append(o)
                break
        else:
            places.append([o])
    best: list[tuple] = []
    for o in [o for g in places[:6] for o in g[:3]]:
        s1, R1, t1 = _refine(d, *o[1:], tol)
        inl = errors(d, s1, R1, t1) < tol
        best.append((_votes(d, inl), s1, R1, t1, inl))
    if not best:
        return None, {**rec, "reason": "no similarity fits three matches"}
    best.sort(key=lambda b: -b[0])
    if not any(elsewhere(o, best[0]) for o in best[1:]):
        # with many matches the 60 best starts are all the same place, and a second one with 64% of its votes went
        # unreported (12-23, a room and its copy): look once more among the matches the best place does not explain
        left = np.flatnonzero(errors(d, *best[0][1:4]) >= 2 * tol)
        if len(left) >= MIN_PAIR and len(hyp):
            dl = {k: v[left] for k, v in d.items()}
            some = rng.permutation(len(left))[:1500]
            sub = {k: v[some] for k, v in dl.items()}
            n2 = np.array([(errors(sub, s[h], R[h], t[h]) < 2 * tol).sum() for h in hyp])
            for h in hyp[np.argsort(-n2, kind="stable")[:3]]:
                s1, R1, t1 = _refine(dl, s[h], R[h], t[h], tol)
                inl = errors(d, s1, R1, t1) < tol
                best.append((_votes(d, inl), s1, R1, t1, inl))
        best.sort(key=lambda b: -b[0])
    v, s1, R1, t1, inl = best[0]
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = s1 * R1, t1
    X = d["XA"][inl]
    per = np.unique(d["b"][inl], return_counts=True)[1] if inl.any() else np.zeros(0)
    pera = np.unique(d["a"][inl], return_counts=True)[1] if inl.any() else np.zeros(0)
    rec.update(votes=v, rival=max([o[0] for o in best[1:] if elsewhere(o, best[0])], default=0),
               images_b=int((per >= MIN_PAIR).sum()), images_a=int((pera >= MIN_PAIR).sum()),
               share=round(float(inl.mean()), 3), err=round(float(np.median(errors(d, s1, R1, t1)[inl])), 5) if inl.any() else None,
               resid_cm=_resid(d, s1, R1, t1, inl, m_per_a),
               spread_m=round(float(np.sqrt(X.var(0).sum())) * m_per_a, 3) if len(X) else 0.0)
    return S, rec
