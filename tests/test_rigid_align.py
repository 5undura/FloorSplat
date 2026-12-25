"""rigid_align: the similarity between two sections from all their matches at once, each section kept rigid."""
import sqlite3

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Ro

from floorsplat.colmap import model as cm, rigid_align as ra, seam_register as sr

K = np.array([580.0, 580.0, 320.0, 240.0])


def _look(c, target):
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])                  # cam_from_world


def _section(ids, cams, X, noise, rng):
    """COLMAP model of cameras (R, c) seeing points X (pid = row + 1), every point seen becomes a 2D point."""
    ims = {}
    for i, (R, c) in zip(ids, cams):
        Y = (X - c) @ R.T
        uv = Y[:, :2] / Y[:, 2:] * K[:2] + K[2:]
        see = np.flatnonzero((Y[:, 2] > .2) & (uv > 0).all(1) & (uv < [640, 480]).all(1))
        q = Ro.from_matrix(R).as_quat()
        ims[i] = cm.Image(i, q[[3, 0, 1, 2]], -R @ c, 1, f"{i}.jpg", uv[see] + rng.normal(0, noise, (len(see), 2)), see + 1)
    pts = {k + 1: cm.Point3D(k + 1, x, np.zeros(3, np.uint8), 0.5, np.zeros((0, 2), np.uint32)) for k, x in enumerate(X)}
    return cm.Model({1: cm.Camera(1, 1, 640, 480, K)}, ims, pts)


def _move(m, s, R, t):
    """The same section in its own units: X' = s R X + t."""
    ims = {i: cm.Image(i, Ro.from_matrix(im.R @ R.T).as_quat()[[3, 0, 1, 2]], s * im.t - im.R @ R.T @ t, 1, im.name, im.xy, im.pid)
           for i, im in m.images.items()}
    return cm.Model(m.cameras, ims, {k: cm.Point3D(k, s * R @ p.xyz + t, p.rgb, p.error, p.track) for k, p in m.points.items()})


def _db(path, A, B, wrong=0.0, rng=None):
    """Matches: features of A and B on the same point; `wrong` = share of matches replaced by random ones."""
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
        for a, ia in A.images.items():
            for b, ib in B.images.items():
                _, k, l = np.intersect1d(ia.pid, ib.pid, return_indices=True)
                if len(k) < 6:
                    continue
                if wrong:
                    bad = rng.random(len(l)) < wrong
                    l = np.where(bad, rng.integers(0, len(ib.pid), len(l)), l)
                m = np.c_[k, l] if a < b else np.c_[l, k]
                c.execute("INSERT INTO two_view_geometries VALUES (?,?,2,?)",
                          (min(a, b) * ra.MAX_ID + max(a, b), len(m), m.astype(np.uint32).tobytes()))
    return path


@pytest.fixture
def pair():
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-3, 3, 900), rng.uniform(2, 4, 900), rng.uniform(0, 2.5, 900)]
    cam = lambda x, tx: (_look(np.array([x, rng.uniform(-.5, .5), 1.4]), np.array([tx, 3, 1.2])), np.array([x, 0, 1.4]))
    A = _section(range(1, 13), [cam(x, x) for x in np.linspace(-3, 0.5, 12)], X, 0.5, rng)
    B = _section(range(20, 32), [cam(x, x) for x in np.linspace(-0.5, 3, 12)], X, 0.5, rng)
    s, R, t = 1.7, Ro.from_euler("xyz", [20, -35, 130], degrees=True).as_matrix(), np.array([4.0, -2, 1])
    truth = np.eye(4)                                        # B units -> A
    truth[:3, :3], truth[:3, 3] = R.T / s, -R.T @ t / s
    return A, _move(B, s, R, t), truth, rng


def test_finds_the_similarity_among_wrong_matches(pair, tmp_path):
    A, B, truth, rng = pair
    d = ra.correspondences(_db(tmp_path / "db.db", A, B, 0.6, rng), A, B)
    C = np.array([im.center for im in B.images.values()])
    S, rec = ra.align(d, C)
    assert np.abs((C @ S[:3, :3].T + S[:3, 3]) - (C @ truth[:3, :3].T + truth[:3, 3])).max() < 0.03
    assert rec["votes"] >= sr.RIGID_VOTES and rec["images_b"] >= 6 and rec["rival"] < sr.RIGID_RIVAL * rec["votes"]
    assert 0.25 < rec["share"] < 0.55 and rec["resid_cm"]["rms"] < 3


def test_finds_the_similarity_with_one_match_in_ten_right(pair, tmp_path):
    """The cheap first scoring drew other rows for every field, so it ranked by nothing and 60 starts were taken blindly (12-23)."""
    A, B, truth, rng = pair
    C = np.array([im.center for im in B.images.values()])
    S, rec = ra.align(ra.correspondences(_db(tmp_path / "db.db", A, B, 0.9, rng), A, B), C)
    assert np.abs((C @ S[:3, :3].T + S[:3, 3]) - (C @ truth[:3, :3].T + truth[:3, 3])).max() < 0.03 and rec["votes"] > 300


def test_a_shared_sign_alone_does_not_place(tmp_path):
    """An exit sign that hangs on every floor put a corridor onto another floor (ADVIO, 24 images, 80 points agreed): the
    image pairs that share only the sign do not vote."""
    rng = np.random.default_rng(5)
    sign = np.array([0, 3, 2.2]) + rng.uniform(-.05, .05, (80, 3)) * [1, .2, 1]
    cams = [(_look(np.array([x, 0, 1.4]), np.array([x / 2, 3, 1.9])), np.array([x, 0, 1.4])) for x in np.linspace(-1, 1, 12)]
    A = _section(range(1, 13), cams, sign, 0.3, rng)
    B = _section(range(20, 32), cams, sign, 0.3, rng)
    d = ra.correspondences(_db(tmp_path / "db.db", A, B), A, B)
    assert (ra.spans(d) < ra.MIN_SPAN).all() and len(d["a"]) > 1000
    S, rec = ra.align(d, np.array([im.center for im in B.images.values()]))
    assert S is None and "small things" in rec["reason"]


def test_random_matches_get_few_votes(pair, tmp_path):
    A, B, _, rng = pair
    _, rec = ra.align(ra.correspondences(_db(tmp_path / "db.db", A, B, 1.0, rng), A, B), np.zeros((1, 3)))
    assert rec.get("votes", 0) < sr.RIGID_VOTES


@pytest.mark.parametrize("keep", [1.0, 0.65])
def test_look_alike_places_are_reported(pair, tmp_path, keep):
    """Half of A's points also exist 5 m away (a second, identical room): both places collect votes. keep 0.65: the second
    place has fewer matches, so none of the 60 best starts lead there (12-23: a room and its copy, rival 0 reported)."""
    A, B, truth, rng = pair
    db = _db(tmp_path / "db.db", A, B)
    d = ra.correspondences(db, A, B)
    near = rng.random(d["pb"].max() + 1)[d["pb"]] < keep
    far = {k: v[near].copy() for k, v in d.items()}
    far["XA"] = far["XA"] + [5.0, 0, 0]
    far["ta"] = far["ta"] - np.einsum("nij,j->ni", far["Ra"], [5.0, 0, 0])
    far["a"], far["pa"] = far["a"] + 100, far["pa"] + 10000
    both = {k: np.concatenate([d[k], far[k]]) for k in d}
    _, rec = ra.align(both, np.array([im.center for im in B.images.values()]))
    assert rec["rival"] >= sr.RIGID_RIVAL * rec["votes"]


def test_no_matches():
    assert ra.align({}, np.zeros((1, 3)))[0] is None


def test_seam_register_uses_the_rigid_alignment(pair, tmp_path):
    """_rigid builds B's points with COLMAP and accepts, refuses or reports look-alikes from the votes."""
    A, B, truth, rng = pair
    db = _db(tmp_path / "db.db", A, B)
    names = [im.name for im in B.images.values()]
    C = np.array([im.center for im in B.images.values()])

    def colmap(op, *args):
        a = dict(zip(args[::2], args[1::2]))
        init = cm.read_model(a["--input_path"])
        assert op == "point_triangulator" and {im.name for im in init.images.values()} == {f"b__{n}" for n in names}
        cm.write_model(B, a["--output_path"])
        return type("R", (), {"ok": True, "code": 0})()

    def run(work):
        work.mkdir()
        return sr._rigid(work, db, tmp_path, B, names, range(len(names)), {im.name: (i, 1) for i, im in B.images.items()},
                         [1] * len(names), {("b", 1): 1}, A, C, 1.0, sr.Opts(min_images=20), colmap)
    S, rec = run(tmp_path / "w")
    assert np.abs((C @ S[:3, :3].T + S[:3, 3]) - (C @ truth[:3, :3].T + truth[:3, 3])).max() < 0.03 and "reason" not in rec
    with sqlite3.connect(db) as c:                           # one image pair left: not enough images of B
        c.execute("DELETE FROM two_view_geometries WHERE rowid > 1")
    S, rec = run(tmp_path / "w2")
    assert S is None and "images <" in rec["reason"] and not rec.get("look_alike")


def test_link_uses_the_rigid_alignment_before_registering_images(tmp_path, monkeypatch, pair):
    """link: enough agreeing matches place the section without image_registrator; the record says which way was used."""
    import json
    from test_q_link_joint import TRUE_ROOM, fake_colmap, make_two_sections
    from floorsplat.stages.base import StageContext
    from floorsplat.stages.link import Link
    good = {"votes": 200, "rival": 10, "images_b": 9, "images_a": 5, "share": 0.9, "spread_m": 1.2, "matches": 400}
    for k, (rec, want) in enumerate([(good, "rigid"), ({**good, "share": 0.3}, None), ({**good, "spread_m": 0.1}, None)]):
        pr = make_two_sections(tmp_path / f"p{k}")
        calls = []
        monkeypatch.setattr("floorsplat.colmap.runner.run", fake_colmap(pr, calls))
        monkeypatch.setattr(ra, "linked_images", lambda db, A, B: {"room__x", "room__y"})
        monkeypatch.setattr(ra, "correspondences", lambda *a: {})
        monkeypatch.setattr(ra, "align", lambda *a, rec=rec, **kw: (TRUE_ROOM.copy(), dict(rec)))
        assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
        IA = json.loads((pr.link / "init_align.json").read_text())["room"]
        assert ("image_registrator" in calls) == (want is None) and IA["fit"].get("method") == want
        assert bool(IA["rigid"][0].get("rejected")) == (want is None)
        M = np.array(json.loads(pr.link_json.read_text())["sections"]["room"]["matrix_4x4"])
        assert np.allclose(M, TRUE_ROOM, atol=1e-5)


def test_link_does_not_attach_one_by_one_between_look_alikes(tmp_path, monkeypatch, pair):
    """12-23, a room and its copy 3 m apart: refused as look-alike, then image_registrator split the images over both and
    link took the mean (0.5 m off, not marked weak)."""
    import json
    from test_q_link_joint import TRUE_ROOM, fake_colmap, make_two_sections
    from floorsplat.stages.base import StageContext
    from floorsplat.stages.link import Link
    pr = make_two_sections(tmp_path / "p")
    calls = []
    monkeypatch.setattr("floorsplat.colmap.runner.run", fake_colmap(pr, calls))
    monkeypatch.setattr(ra, "linked_images", lambda db, A, B: {"room__x", "room__y"})
    monkeypatch.setattr(ra, "correspondences", lambda *a: {})
    two = {"votes": 200, "rival": 180, "images_b": 9, "images_a": 5, "share": 0.52, "spread_m": 1.2, "matches": 400}
    monkeypatch.setattr(ra, "align", lambda *a, **kw: (TRUE_ROOM.copy(), dict(two)))
    assert Link().run(StageContext(pr, None, None, lambda m: None)).ok
    IA = json.loads((pr.link / "init_align.json").read_text())["room"]
    assert "image_registrator" not in calls and IA["weak"] and "look alike" in IA["attempts"][0]["rejected"]


def test_linked_images(pair, tmp_path):
    A, B, _, _ = pair
    db = _db(tmp_path / "db.db", A, B)
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        c.executemany("INSERT INTO images VALUES (?,?)", [(i, f"{t}{i}") for t, m in (("a", A), ("b", B)) for i in m.images])
    got = ra.linked_images(db, set(A.images), set(B.images))
    assert got and all(n.startswith("b") for n in got)
    assert not ra.linked_images(db, set(), set(B.images))


def test_far_points_do_not_refuse_a_right_placement():
    """Looking down a 25 m corridor: 3 px of misfit are 8 cm at the far end, over merge.seam_image_max_resid (5 cm)."""
    rng, n, I = np.random.default_rng(0), 400, np.eye(3)
    X = np.c_[rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(2, 25, n)]
    d = {"Ra": np.repeat(I[None], n, 0), "Rb": np.repeat(I[None], n, 0), "ta": np.zeros((n, 3)), "tb": np.zeros((n, 3)),
         "XA": X, "XB": X, "na": X[:, :2] / X[:, 2:] + rng.normal(0, 0.003, (n, 2)), "nb": X[:, :2] / X[:, 2:]}
    r = ra._resid(d, 1.0, I, np.zeros(3), np.ones(n, bool), 1.0)
    ok, rec = sr._judge(np.eye(4), {"method": "rigid", "inliers": 20, "inlier_frac": 1.0, "resid_cm": r, "spread_m": 5.0}, sr.Opts())
    assert ok is not None, rec["reason"]
