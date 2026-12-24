"""The faster versions of the see-through rays, the pair checks and the revisit numbers give the results of the plain rules
they replaced (experiments/code_speed). The plain rules are written out here."""
import numpy as np
import pytest

from floorsplat import plyio
from floorsplat.colmap import model as cm
from floorsplat.colmap import pair_verify as pv
from floorsplat.colmap import revisit
from floorsplat.walls import repair
from floorsplat.walls.planes import WALL, Plane

rng0 = np.random.default_rng


def _wall():
    return Plane("r:w0", WALL, "r", np.array([0.0, 1, 0]), 0.0, np.zeros(3), np.array([1.0, 0, 0]), np.array([0.0, 0, 1]),
                 (4.0, 2.5))


def _splats(n, seed=0):
    r = rng0(seed)
    d = {"x": r.uniform(-0.5, 4.5, n), "y": r.normal(-0.1, 0.25, n), "z": r.uniform(-0.3, 2.8, n), "opacity": r.normal(-3, 3, n)}
    for i in range(3):
        d[f"scale_{i}"] = np.log(r.choice([0.004, 0.02, 0.06, 0.099, 0.25, 0.8], n,
                                          p=[0.3, 0.4, 0.15, 0.1, 0.04, 0.01]) * r.uniform(0.7, 1.0, n))
    for i in range(4):
        d[f"rot_{i}"] = r.normal(size=n)
    return d


def _plain_cov(d, g, pl, T, cam, wins, max_search=0.3):
    """Coverage of one ray per window, splat by splat."""
    D = T - cam
    L = np.linalg.norm(D)
    D = D / L
    cos = max(-(D @ pl.n), 1e-3)
    t0, t1 = L - max(a for a, _ in wins) / cos, L + max(b for _, b in wins) / cos
    mu = np.stack([d[k][g] for k in "xyz"], 1)
    s = np.exp(np.stack([d[f"scale_{i}"][g] for i in range(3)], 1))
    R = plyio.quat_to_mat(np.stack([d[f"rot_{i}"][g] for i in range(4)], 1))
    op = 1 / (1 + np.exp(-d["opacity"][g]))
    ts = np.linspace(t0, t1, int(np.ceil((t1 - t0) / max_search)) + 1)
    near = (np.linalg.norm(mu[:, None] - (cam + ts[:, None] * D)[None], axis=2) <= max_search).any(1)
    near |= 3 * s.max(1) > max_search
    out = []
    for a, b in wins:
        tau = 0.0
        for i in np.flatnonzero(near):
            S = R[i] @ np.diag(s[i] ** -2.0) @ R[i].T
            t = np.clip((mu[i] - cam) @ S @ D / (D @ S @ D), L - a / cos, L + b / cos)
            x = cam + t * D - mu[i]
            al = min(op[i] * np.exp(-0.5 * x @ S @ x), 0.99)
            tau -= np.log1p(-al) if al > 1e-4 else 0.0
        out.append(1 - np.exp(-tau))
    return out


@pytest.mark.parametrize("wins", [None, [(0.06, 0.5), (0.05, 0.05), (-0.04, 0.5)]])
def test_ray_coverage_same_as_splat_by_splat(wins):
    pl, d, r = _wall(), _splats(1500), rng0(1)
    T = pl.point(r.uniform(0.1, 3.9, 30), r.uniform(0.1, 2.4, 30))
    cams = np.stack([r.uniform(0, 4, 4), r.uniform(0.3, 3, 4), r.uniform(1, 2, 4)], 1)
    g = np.flatnonzero(r.random(1500) < 0.9)
    rt, rc, cov = repair._ray_cov_rays(d, g, pl, T, r.random((30, 4)) < 0.8, cams, behind=0.5, front=0.06, n_cams=3, windows=wins)
    want = np.array([_plain_cov(d, g, pl, T[i], cams[c], wins or [(0.06, 0.5)]) for i, c in zip(rt, rc)])
    assert len(rt) > 50 and 0.05 < want.mean() < 0.95                 # neither all empty nor all opaque
    np.testing.assert_allclose(cov.reshape(want.shape), want, atol=1e-10)


def test_near_plane_same_as_testing_every_splat():
    pl = _wall()
    P = rng0(2).uniform(-2, 6, (5000, 3))
    sd = P @ pl.n - pl.d
    want = np.flatnonzero((sd > -0.8) & (sd < 0.36) & pl.contains_uv(pl.uv(P), 1.5))
    assert len(want) and np.array_equal(repair._near_plane(P, pl, 0.5, 0.06), want)


def test_relative_poses_threads_same_as_loop(monkeypatch):
    r = rng0(3)
    K, z, jobs = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), np.zeros(4), []
    for k in range(60):
        X = np.c_[r.uniform(-2, 2, (60, 2)), r.uniform(3, 6, 60)]
        a = r.uniform(-0.2, 0.2)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Y = X @ R.T + r.normal(0, 0.3, 3)
        p, q = ((V[:, :2] / V[:, 2:]) * 500 + [320, 240] + r.normal(0, 0.5, (60, 2)) for V in (X, Y))
        q[:20] = r.uniform(0, 480, (20, 2))                           # wrong matches
        n = 3 if k == 7 else 60                                       # too few points: None
        jobs.append((p[:n], q[:n], K, z))
    monkeypatch.setattr(pv.os, "cpu_count", lambda: 1)
    loop = pv.relative_poses(jobs)
    monkeypatch.setattr(pv.os, "cpu_count", lambda: 4)
    threads = pv.relative_poses(jobs)
    assert loop[7] is None and threads[7] is None and sum(x is not None for x in loop) > 40
    for x, y in zip(loop, threads):
        assert (x is None) == (y is None)
        if x is not None:
            assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])


def test_assess_same_as_plain_medians():
    r = rng0(4)
    ids = r.permutation(np.arange(5, 905))[:400]
    pts = {int(i): cm.Point3D(int(i), r.normal(0, 1, 3), np.zeros(3, np.uint8), 0.0, np.zeros((0, 2), np.int32)) for i in ids}
    cams = {1: cm.Camera(1, 1, 640, 480, np.array([500.0, 500, 320, 240]))}
    ims, kp = {}, {}
    for i in range(1, 9):
        q = r.normal(size=4)
        im = cm.Image(i, q / np.linalg.norm(q), r.normal(0, 1, 3) if i != 8 else ims[1].t, 1, f"f_{i:05d}_0.jpg")
        if i == 8:
            im.q = ims[1].q                                           # same pose as image 1: no baseline
        im.pid = np.where(r.random(80) < 0.6, r.choice(ids, 80), -1).astype(np.int64)
        im.pid[:3] = 5000                                             # a point that is not in the model
        ims[i], kp[i] = im, r.normal(0, 0.5, (90, 2))                 # more keypoints than im.pid
    model = cm.Model(cams, ims, pts)
    pairs = {10 * a + b: (a, b, r.integers(0, 95, (int(r.integers(1, 60)), 2))) for a in ims for b in ims if a < b}
    pd = revisit.PairData({i: im.name for i, im in ims.items()}, {i: i for i in ims}, kp, pairs)
    recs = {x["pid"]: x for x in revisit.assess(model, pd, 1.8, min_points=4)}
    kinds = set()
    for pid, (a, b, m) in pairs.items():
        A, B = ims[a], ims[b]
        both = [(A.pid[i], B.pid[j]) for i, j in m if i < 80 and j < 80 and A.pid[i] in pts and B.pid[j] in pts]
        off = float(np.median([np.linalg.norm(pts[i].xyz - pts[j].xyz) for i, j in both])) if len(both) >= 4 else None
        Rel = B.R @ A.R.T
        t = B.t - Rel @ A.t
        k = m[(m < 90).all(1)]
        if np.linalg.norm(t) < revisit.MIN_BASELINE or not len(k):
            epi = np.nan
        else:
            t = t / np.linalg.norm(t)
            E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ Rel
            x, y = np.c_[kp[a][k[:, 0]], np.ones(len(k))], np.c_[kp[b][k[:, 1]], np.ones(len(k))]
            l2, l1 = x @ E.T, y @ E
            epi = np.median(abs((y * l2).sum(1)) / np.sqrt((l2[:, :2] ** 2).sum(1) + (l1[:, :2] ** 2).sum(1))) * 500
        x = recs[pid]
        kinds.add(x["kind"])
        assert (x["off"] is None) == (off is None) and (off is None or abs(x["off"] - off) < 1e-12)
        assert np.isclose(x["epi"], epi, rtol=1e-9, equal_nan=True)
        assert x["kind"] == ("unknown" if off is None else "same" if off < 1.8 else "lookalike")
    assert kinds == {"same", "lookalike", "unknown"} and np.isnan(recs[18]["epi"])
