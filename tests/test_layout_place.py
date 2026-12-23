"""Placement of a room from its local floor plan (colmap/layout_place.py), decided by images (auto_place.by_layout)."""
import math
from pathlib import Path

import numpy as np
import pytest

from floorsplat.colmap import auto_place, layout_place as lp, model as cm, seam_register

# corridor 0..20 x 0..2, four rooms above it: (x0, x1, depth, door x)
ROOMS = [(0, 6, 5, 1.6), (6, 11, 7, 9.4), (11, 14.5, 4, 12.2), (14.5, 20, 6, 18.8)]


def segments():
    s = [((0, 0), (20, 0)), ((0, 0), (0, 2)), ((20, 0), (20, 2))]
    for x0, x1, d, c in ROOMS:
        s += [((x0, 2), (c - .5, 2)), ((c + .5, 2), (x1, 2)), ((x0, 2), (x0, 2 + d)), ((x1, 2), (x1, 2 + d)), ((x0, 2 + d), (x1, 2 + d))]
    return np.array(s, float)


def scene(rng):
    P = []
    for a, b in segments():
        n = int(np.linalg.norm(b - a) * 2.6 * 25)
        P.append(np.c_[a + (b - a) * rng.random((n, 1)), rng.uniform(0, 2.6, n)])
    for x0, x1, y0, y1 in [(0, 20, 0, 2)] + [(r[0], r[1], 2, 2 + r[2]) for r in ROOMS]:
        n = int((x1 - x0) * (y1 - y0) * 15)
        P.append(np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.choice([0, 2.6], n)])
    return np.concatenate(P)


def film(rng, P, way, T):
    """COLMAP-like model of a walk along way: points seen at least 3 times past the walls, moved by T."""
    way, seg = np.array(way, float), segments()
    C = [way[0]]
    for a, b in zip(way[:-1], way[1:]):
        n = max(1, int(np.linalg.norm(b - a) / 0.3))
        C += [a + (b - a) * t for t in np.arange(1, n + 1) / n]
    C = np.c_[C, np.full(len(C), 1.4)]
    A, D = seg[:, 0], seg[:, 1] - seg[:, 0]
    tracks = [[] for _ in P]
    for i, c in enumerate(C):
        v = P[:, :2] - c[:2]
        r = np.linalg.norm(v, axis=1)
        k = np.flatnonzero((r < 8) & (r > 0.3) & (rng.random(len(P)) < 0.35))
        q = v[k] * (1 - 0.04 / r[k])[:, None]
        w = A - c[:2]
        den = q[:, 0, None] * D[None, :, 1] - q[:, 1, None] * D[None, :, 0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        t = (w[:, 0] * D[:, 1] - w[:, 1] * D[:, 0])[None] / den
        u = (w[None, :, 0] * q[:, 1, None] - w[None, :, 1] * q[:, 0, None]) / den
        for j in k[~((t > 0) & (t < 1) & (u >= 0) & (u <= 1)).any(1)]:
            tracks[j].append((i + 1, 0))
    X = (P + rng.normal(0, 0.02, P.shape)) @ T[:3, :3].T + T[:3, 3]
    Cm = C @ T[:3, :3].T + T[:3, 3]
    ims = {i + 1: cm.Image(i + 1, np.array([1.0, 0, 0, 0]), -c, 1, f"{i:05d}.jpg") for i, c in enumerate(Cm)}
    pts = {j: cm.Point3D(j, X[j], np.zeros(3), 0.5, np.array(t)) for j, t in enumerate(tracks) if len(t) >= 3}
    return cm.Model({}, ims, pts)


def room_walk(k):
    x0, x1, d, c = ROOMS[k]
    return [(c - 1.5, 1), (c, 1), (c, 2.8), (x0 + 1, 3), (x0 + 1, 1 + d), (x1 - 1, 1 + d), (x1 - 1, 3), (c, 2.8), (c, 1), (c + 1.0, 1)]


@pytest.fixture(scope="module")
def building():
    rng = np.random.default_rng(3)
    P = scene(rng)
    T = lp._sim(127.0, 1.06, (5.0, -3.0), np.zeros(2))          # the room's own frame: turned, 6% too large
    return film(rng, P, [(.8, 1), (19.2, 1), (.8, 1)], np.eye(4)), film(rng, P, room_walk(1), T), np.linalg.inv(T)


def off(M, truth, m):
    C = np.array([im.center for im in m.images.values()])
    return np.linalg.norm((C @ M[:3, :3].T + M[:3, 3]) - (C @ truth[:3, :3].T + truth[:3, 3]), axis=1).max()


def test_room_is_found_from_walls_and_walked_space(building):
    corridor, room, truth = building
    A, B = lp.cells(corridor, np.eye(4)), lp.cells(room, np.eye(4))
    assert A.yaw == pytest.approx(0, abs=1) and B.yaw == pytest.approx(37, abs=1.5)
    c = lp.candidates(A, B)
    assert any(off(f["M"], truth, room) < 0.6 for f in c[:3]), [round(off(f["M"], truth, room), 2) for f in c]
    assert all(np.linalg.det(f["M"][:3, :3]) > 0 for f in c)
    assert [f["score"] for f in c] == sorted((f["score"] for f in c), reverse=True)


def test_nothing_to_match_gives_no_candidate():
    e = np.zeros((0, 2))
    assert lp.candidates(lp.Cells(e, np.zeros(0), e, e, None), lp.Cells(e, np.zeros(0), e, e, None)) == []
    c = lp.cells(cm.Model({}, {1: cm.Image(1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "a.jpg")}, {}), np.eye(4))
    assert len(c.wall) == 0 and len(c.path) == 1


def run_place(building, tmp_path, monkeypatch, confirm, **kw):
    """auto_place.place with the first image search failing; confirm(start 4x4) -> (S or None, inliers) from a candidate."""
    corridor, room, _ = building
    models = {Path("corr"): corridor, Path("room"): room}
    monkeypatch.setattr(auto_place.cmodel, "read_model", lambda d: models[Path(d)])
    calls = []

    def align(exe, a, b, MA, MB, work, opts, *args, **k):
        calls.append(opts.select)
        if opts.select == "even":
            return None, {"reason": "too few images"}
        S, n = confirm(np.linalg.inv(MA) @ MB)
        return S, {"inliers": n, "reason": None if S is not None else "no", "resid_cm": {"rms": 1.0}}
    monkeypatch.setattr(seam_register, "align_pair", align)
    src = {n: seam_register.Source(n, Path(n), Path(n)) for n in ("corr", "room")}
    out = auto_place.place(["corr", "room"], src, "colmap", tmp_path, seam_register.Opts(),
                           given={"corr": (np.eye(4), 1.0), "room": (np.eye(4), 1.0)}, **kw)
    return out, calls


def test_images_confirm_the_right_candidate(building, tmp_path, monkeypatch):
    truth = building[2]
    rel = {}

    def confirm(start):                     # images agree only when the start is where the room really is
        if off(start, rel["S"], building[1]) < 1.0:
            return rel["S"], 20
        return None, 0
    # place() works in its own frame of each section: the true relation is corridor model <- room model
    rel["S"] = truth
    out, calls = run_place(building, tmp_path, monkeypatch, confirm)
    r = out["room"]
    assert r["source"] == "auto_layout" and r["ref"] == "corr" and r["layout"]["used"] >= 1
    np.testing.assert_allclose(r["matrix"], out["corr"]["matrix"] @ truth, atol=1e-9)
    assert calls[0] == "even" and set(calls[1:]) == {"near"}


def test_room_with_a_size_guess_far_off(building, tmp_path, monkeypatch):
    """Size guessed 35% too large on top: the second, wider search finds it (the first covers 0.8 to 1.25)."""
    corridor, room, truth = building
    F = np.diag([1.35 / 1.06] * 3 + [1.0])
    big = cm.Model({}, {k: cm.Image(k, im.q, -F[:3, :3] @ im.center, 1, im.name) for k, im in room.images.items()},
                   {k: cm.Point3D(k, F[:3, :3] @ p.xyz, p.rgb, p.error, p.track) for k, p in room.points.items()})
    t = truth @ np.linalg.inv(F)
    b2 = (corridor, big, t)
    out, _ = run_place(b2, tmp_path, monkeypatch, lambda s: (t, 20) if off(s, t, big) < 1.0 else (None, 0))
    r = out["room"]
    assert r["source"] == "auto_layout" and r["layout"]["used"] > 5
    np.testing.assert_allclose(r["matrix"], out["corr"]["matrix"] @ t, atol=1e-9)


def test_few_images_count_only_when_they_land_on_the_candidate(building, tmp_path, monkeypatch):
    truth, room = building[2], building[1]
    out, _ = run_place(building, tmp_path, monkeypatch, lambda s: (truth, 5) if off(s, truth, room) < 0.6 else (None, 0))
    assert out["room"]["source"] == "auto_layout"
    away = lp._sim(0, 1, (1.2, 0), np.zeros(2)) @ truth
    out, _ = run_place(building, tmp_path, monkeypatch, lambda s: (away, 5) if off(s, truth, room) < 0.6 else (None, 0))
    assert out["room"]["source"] == "auto_beside"
    assert any("somewhere else" in (i["reason"] or "") for c in out["room"]["layout"]["candidates"] for i in c["images"])


def test_unconfirmed_or_contradicting_candidates_are_not_used(building, tmp_path, monkeypatch):
    out, _ = run_place(building, tmp_path, monkeypatch, lambda s: (None, 0))
    assert out["room"]["source"] == "auto_beside" and "no candidate position confirmed" in out["room"]["layout"]["reason"]
    assert out["room"]["layout"]["candidates"][0]["images"][0]["ok"] is False
    out, _ = run_place(building, tmp_path, monkeypatch, lambda s: (s, 20))           # every candidate "confirmed"
    assert out["room"]["source"] == "auto_beside" and "look alike" in out["room"]["layout"]["reason"]
    out, calls = run_place(building, tmp_path, monkeypatch, lambda s: (s, 20), layout=False)
    assert out["room"]["source"] == "auto_beside" and calls == ["even"] and "layout" not in out["room"]


def test_scale_and_turn_of_the_shift_matrix():
    M = lp._sim(90, 2.0, (1, 0), np.array([3.0, 4.0]))
    np.testing.assert_allclose(M[:2, :2] @ [3, 4] + M[:2, 3], [4, 4])
    assert np.cbrt(np.linalg.det(M[:3, :3])) == pytest.approx(2) and math.isclose(M[2, 3], 0)


def test_more_images_are_tried_before_the_floor_plan(building, tmp_path, monkeypatch):
    corridor, room, truth = building
    models = {Path("corr"): corridor, Path("c2"): corridor, Path("room"): room}
    monkeypatch.setattr(auto_place.cmodel, "read_model", lambda d: models[Path(d)])
    src = {n: seam_register.Source(n, Path(n), Path(n)) for n in ("corr", "c2", "room")}
    given = {n: (np.eye(4), 1.0) for n in src}

    def run(result, **kw):
        calls = []

        def align(exe, a, b, MA, MB, work, opts, *args, **k):
            calls.append((opts.select, opts.max_images))
            if b.name == "c2":                               # second corridor section, on top of the first
                return np.eye(4), {"inliers": 30, "registered_b": 30, "resid_cm": {"rms": 1.0}}
            S, n = result(a.name) if opts.max_images == 150 else (None, 0)
            return S, {"inliers": n, "registered_b": n, "reason": "no", "resid_cm": {"rms": 1.0}}
        monkeypatch.setattr(seam_register, "align_pair", align)
        out = auto_place.place(["corr", "c2", "room"], src, "colmap", tmp_path, seam_register.Opts(max_images=60),
                               given=given, layout=False, **kw)
        return out["room"], calls, out["corr"]["matrix"]
    r, calls, Mc = run(lambda ref: (truth, 80) if ref == "corr" else (None, 0), dense=150)
    assert r["source"] == "auto_images" and r["search"] == "dense" and r["ref"] == "corr" and ("even", 150) in calls
    np.testing.assert_allclose(r["matrix"], Mc @ truth, atol=1e-9)
    away = lp._sim(0, 1, (6.0, 0), np.zeros(2)) @ truth
    r, _, _ = run(lambda ref: (truth, 80) if ref == "corr" else (away, 60), dense=150)      # two places, both well supported
    assert r["source"] == "auto_beside"
    r, _, _ = run(lambda ref: (truth, 80) if ref == "corr" else (away, 25), dense=150)      # the other one is weak
    assert r["ref"] == "corr"
    r, calls, _ = run(lambda ref: (truth, 80), dense=0)
    assert r["source"] == "auto_beside" and all(c == ("even", 60) for c in calls)


def test_sample_even():
    i = seam_register.sample_even(1100, 150)
    assert i[0] == 0 and i[-1] == 1099 and len(i) == 150 and np.diff(i).max() <= 8
    assert list(seam_register.sample_even(5, 150)) == [0, 1, 2, 3, 4]
