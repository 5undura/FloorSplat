"""Link: sections that share only a few 3D points must not pull at each other, and a bent section is reported
(experiments/link_trust)."""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from floorsplat import config, plyio
from floorsplat.colmap import model as cm
from floorsplat.colmap import sfm_link as sl
from floorsplat.colmap.rigid_align import MAX_ID
from floorsplat.stages.link import warnings_for


def _cam(i, C, name, yaw=0.0):
    a = np.radians(yaw)
    R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return cm.Image(i, plyio.mat_to_quat(R[None])[0], -R @ np.asarray(C, float), 1, name, np.zeros((0, 2)), np.zeros(0, np.int64))


def _model(ims, tracks=()):
    pts = {k: cm.Point3D(k, np.asarray(x, float), np.zeros(3, np.uint8), 0.5, np.array([[i, 0] for i in t]))
           for k, (x, t) in enumerate(tracks, 1)}
    return cm.Model({1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))}, {i.id: i for i in ims}, pts)


def _section(n, k=8):
    return sl.SectionInput(n, None, np.eye(4), model=_model([_cam(i + 1, (i * 1.0, 0.3 * (i % 2), 0), f"{i}.jpg", 3 * i) for i in range(k)]))


def _joint(S, place, shift=0):
    ims, i = [], 0
    for n, s in S.items():
        for nm, (R, C) in sl.poses(s.model, place[n]).items():
            i += 1
            ims.append(cm.Image(i, plyio.mat_to_quat(R[None])[0], -R @ C, 1, sl.bname(n, nm), np.zeros((0, 2)), np.zeros(0, np.int64)))
    return ims


def sim(s, t):
    M = np.eye(4)
    M[:3, :3] *= s
    M[:3, 3] = t
    return M


def test_shared_tracks_counts_points_per_pair():
    J = _model([_cam(1, (0, 0, 0), "a__1"), _cam(2, (1, 0, 0), "b__1"), _cam(3, (2, 0, 0), "c__1"), _cam(4, (3, 0, 0), "a__2")],
               [((0, 0, 1), [1, 4]), ((0, 0, 1), [1, 2]), ((0, 0, 1), [2, 4, 3])])
    assert sl.shared_tracks(J) == {("a", "b"): 2, ("a", "c"): 1, ("b", "c"): 1}


def test_drop_matches_keeps_own_and_tied(tmp_path):
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(db)) as c:
        c.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        c.executemany("INSERT INTO images VALUES (?, ?)", [(1, "a__1"), (2, "a__2"), (3, "b__1"), (4, "c__1")])
        for t in ("matches", "two_view_geometries"):
            c.execute(f"CREATE TABLE {t} (pair_id INTEGER)")
            c.executemany(f"INSERT INTO {t} VALUES (?)", [(i * MAX_ID + j,) for i, j in ((1, 2), (1, 3), (1, 4), (3, 4))])
        c.commit()
    assert sl.drop_matches(db, {("a", "b")}) == 2
    with closing(sqlite3.connect(db)) as c:
        for t in ("matches", "two_view_geometries"):
            assert {p for (p,) in c.execute(f"SELECT pair_id FROM {t}")} == {MAX_ID + 2, MAX_ID + 3}
    assert sl.drop_matches(db, {("a", "b")}) == 0


def test_groups():
    assert sorted(map(sorted, sl.groups(list("abcde"), [["a", "b"], ["b", "d"], ["c", "e"]]))) == [["a", "b", "d"], ["c", "e"]]


def test_untied_section_goes_back_as_one_piece():
    S = {n: _section(n) for n in "ab"}
    place = {"a": np.eye(4), "b": sim(1.0, (20, 0, 0))}
    J = _model(_joint(S, {"a": np.eye(4), "b": sim(1.2, (22, 1, 0))}))         # BA let b grow and drift
    b0 = min(i for i, im in J.images.items() if im.name.startswith("b"))
    J.points = {1: cm.Point3D(1, np.array([22.0, 1, 1.2]), np.zeros(3, np.uint8), 0.5, np.array([[b0, 0], [b0 + 1, 0]]))}
    C = {"order": ["a", "b"], "contacts": []}
    rep = sl.gauge_and_report(J, S, place, "a", {"b": {"weak": True}}, C, place, [])
    assert np.allclose(rep["sections"]["b"]["matrix_4x4"], place["b"], atol=1e-6) and rep["sections"]["b"]["untied"]
    assert np.allclose(J.points[1].xyz, (20, 0, 1), atol=1e-6)                 # its points came along
    assert "untied" not in rep["sections"]["a"]
    J = _model(_joint(S, {"a": np.eye(4), "b": sim(1.2, (22, 1, 0))}))
    rep = sl.gauge_and_report(J, S, place, "a", {}, C, place, [["a", "b"]])    # tied: what BA found stays
    assert rep["sections"]["b"]["vs_start"]["scale"] == 1.2 and "untied" not in rep["sections"]["b"]


def test_bend_is_measured_and_reported():
    S = {n: _section(n, 12) for n in "ab"}
    place = {n: np.eye(4) for n in "ab"}
    J = _model(_joint(S, place))
    for im in J.images.values():
        if im.name.startswith("b") and im.center[0] > 7:                      # the last third moved 1.5 m aside
            im.t = im.t - im.R @ np.array([0, 1.5, 0])
    rep = sl.gauge_and_report(J, S, place, "a", {}, {"order": ["a", "b"], "contacts": []})
    assert rep["sections"]["a"]["bend"]["of_size"] < 1e-6 and rep["sections"]["b"]["bend"]["of_size"] > 0.1
    lc = config.parse({"sections": [{"name": "a"}]}).link
    w = [x for x in warnings_for(rep, lc)[0] if "bend it to fit" in x]
    assert len(w) == 1 and w[0].startswith("b:")
    lc.warn_bend = 1.0
    assert not [x for x in warnings_for(rep, lc)[0] if "bend it to fit" in x]


def test_untied_attached_section_is_warned_once():
    lc = config.parse({"sections": [{"name": "a"}]}).link
    ok = {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}
    rep = {"sections": {"a": {"vs_start": ok, "is_ref": True}, "b": {"vs_start": ok, "untied": True}},
           "contacts": [{"a": "a", "b": "b", "xy": [0, 0], "tracks": 12}]}
    w, _ = warnings_for(rep, lc)
    assert [x.startswith("b") for x in w].count(True) == 1 and "one piece" in w[-1] + w[0]


def test_points_far_from_the_contact_tie_too():
    """A corridor filmed towards a hall: 898 shared points, none within 2.5 m of where the cameras meet. Not a weak tie."""
    lc = config.parse({"sections": [{"name": "a"}]}).link
    ok = {"dxy": [0, 0], "yaw_deg": 0, "scale": 1}
    rep = {"sections": {"a": {"vs_start": ok, "is_ref": True}, "b": {"vs_start": ok}},
           "contacts": [{"a": "a", "b": "b", "xy": [0, 0], "tracks": 0}], "shared_points": [["a", "b", 898]]}
    w, notes = warnings_for(rep, lc)
    assert not w and "near it" in notes[0]
    rep["shared_points"] = [["a", "b", 12]]
    assert len(warnings_for(rep, lc)[0]) == 2


def test_one_linked_image_does_not_stop_the_link(tmp_path, monkeypatch):
    """COLMAP's point_triangulator aborts with fewer than two images; one matching image used to end the whole link."""
    from floorsplat.colmap import rigid_align as ra
    from floorsplat.stages.base import StageContext
    from floorsplat.stages.link import Link
    from test_q_link_joint import fake_colmap, make_two_sections
    pr = make_two_sections(tmp_path / "p")
    run = fake_colmap(pr, [])

    def strict(cmd, log_file=None, **kw):
        cmd = [str(c) for c in cmd]
        if cmd[1] == "point_triangulator":
            assert len(cm.read_images(Path(cmd[cmd.index("--input_path") + 1]))) >= 2
        return run(cmd, log_file=log_file, **kw)
    monkeypatch.setattr("floorsplat.colmap.runner.run", strict)
    first = next(iter(cm.read_model(pr.section("room").data_clean / "sparse" / "0").images.values())).name
    monkeypatch.setattr(ra, "linked_images", lambda db, A, B: {"room__" + first})
    assert Link().run(StageContext(pr, None, None, lambda m: None)).ok


def _cams(**f):
    """name -> model with one 704 x 1256 camera of this focal length"""
    return {n: cm.Model({1: cm.Camera(1, 1, 704 + i, 1256, np.array([v, v * 1.01, 352, 628]))}, {}, {}) for i, (n, v) in enumerate(f.items())}


def test_focal_groups_only_one_camera_that_disagrees():
    g = sl.focal_groups(_cams(a=1045, b=1102, c=1066))
    assert set(g) == {"a", "b", "c"} and len(set(g.values())) == 1 and abs(g["a"] - 1066 * 1.01 ** 0.5) < 1e-6
    assert sl.focal_groups(_cams(a=580, b=585)) == {}                       # 0.9% apart: nothing to do
    assert set(sl.focal_groups(_cams(a=1045, b=1080, c=1066, d=1240))) == {"a", "b", "c"}   # d: another camera or zoom
    two = _cams(a=1045, b=1100)
    two["b"].cameras[1].width = 1256
    assert sl.focal_groups(two) == {}                                       # another photo size
    two = _cams(a=1045, b=1100)
    two["b"].cameras[2] = two["b"].cameras[1]
    assert sl.focal_groups(two) == {}                                       # several cameras in one section: left alone


def test_adjusted_section_keeps_old_place_and_new_shape():
    old = _section("b", 12).model
    M = sim(3.0, (5, -2, 1))
    got = {i: cm.Image(i + 50, im.q, im.t.copy(), 7, "b__" + im.name) for i, im in old.images.items() if i > 1}
    last = max(got)
    got[last].t = got[last].t - got[last].R @ np.array([0, 0.05, 0])        # the shape changes a little
    sl.move_model(cm.Model({}, got, {}), M)                                 # and COLMAP may return any size and place
    before = {i: im.center.copy() for i, im in old.images.items()}
    m = sl.adjusted_section(old, got, "b", 60.0)
    d = {i: np.linalg.norm(m.images[i].center - before[i]) for i in before}
    assert d.pop(1) == 0 and 0.03 < d.pop(last) < 0.06 and max(d.values()) < 0.02
    assert abs(m.cameras[1].params[0] - 60) < 1e-9 and old.cameras[1].params[0] == 50     # the section on disk is not touched
    assert np.allclose(old.images[last].center, before[last])


def test_link_uses_one_focal_length(tmp_path, monkeypatch):
    """The room found a focal length 3% off: both are adjusted with the middle one, link still finds the room, a rerun repeats nothing."""
    import json
    from floorsplat.stages.base import StageContext
    from floorsplat.stages.link import Link
    from test_q_link_joint import fake_colmap, make_two_sections
    pr = make_two_sections(tmp_path / "p")
    d = pr.section("room").data_clean / "sparse" / "0"
    m = cm.read_model(d)
    f0 = float(next(iter(m.cameras.values())).params[0])
    for c in m.cameras.values():
        c.params = np.array(c.params, float) * np.array([1.03, 1.03, 1, 1])[:len(c.params)]
    cm.write_model(m, d)
    calls = []
    monkeypatch.setattr("floorsplat.colmap.runner.run", fake_colmap(pr, calls))
    pr.cfg.link.keep_work = True
    assert Link().run(StageContext(pr, None, None, lambda x: None)).ok
    rep = json.loads(pr.link_json.read_text(encoding="utf-8"))
    assert len(rep["focal"]) == 2 and {round(r["focal"], 3) for r in rep["focal"].values()} == {round(f0 * 1.015, 3)}
    assert abs(rep["focal"]["room"]["found"] - f0 * 1.03) < 0.01
    got = {round(float(c.params[0]), 3) for c in cm.read_cameras(pr.link_model).values()}
    assert got == {round(f0 * 1.015, 3)}
    from test_q_link_joint import TRUE_ROOM
    assert np.allclose(rep["sections"]["room"]["matrix_4x4"], TRUE_ROOM, atol=1e-5)
    pr.link_json.unlink()                                                    # stopped before the end: the finished steps stay
    calls.clear()
    assert Link().run(StageContext(pr, None, None, lambda x: None)).ok
    assert "bundle_adjuster" not in calls and "point_triangulator" not in calls
    pr.cfg.link.common_focal = False
    assert Link().run(StageContext(pr, None, None, lambda x: None)).ok
    assert "focal" not in json.loads(pr.link_json.read_text(encoding="utf-8"))
