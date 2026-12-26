"""Size from the camera height (scale_cue.measure_floor_any_unit): the floor of handheld videos in furnished rooms.
experiments/floor_size 12-24: 7 of 10 sections of a real flat found no floor and came out 1.7 to 2.8 times too large."""
import numpy as np
import pytest

from floorsplat.colmap import scale_cue as sc


def room(rng, floor=3000, table=0, bob=0.0, mirror=0.0, unit=1.0):
    """6 x 5 m room, camera 1.4 m high (bob = how much the hand moves it, m), points in units of 1 / unit m."""
    t = np.linspace(0, 2 * np.pi, 120)
    C = np.c_[3 + 1.8 * np.cos(t), 2.5 + 1.3 * np.sin(t), 1.4 + np.interp(np.arange(120), np.arange(0, 130, 8), rng.normal(0, 1, 17)) * bob]
    n = 6000
    walls = np.c_[rng.uniform(0, 6, n), np.where(rng.random(n) < .5, 0, 5), rng.uniform(0, 2.6, n)]
    P = [walls, np.c_[rng.uniform(0, 6, floor), rng.uniform(0, 5, floor), rng.normal(0, .01, floor)]]
    if table:
        P.append(np.c_[rng.uniform(1, 5, table), rng.uniform(1, 4, table), rng.normal(.8, .01, table)])
    if mirror:
        P.append(walls[rng.random(n) < mirror] * [1, 1, -1])
    X = np.concatenate(P)
    return C * unit, X * unit, np.full(len(X), 5)


@pytest.mark.parametrize("unit", [0.2, 1.0, 4.0])
def test_handheld_camera_above_tables(unit):
    C, X, tl = room(np.random.default_rng(1), floor=700, table=2500, bob=0.12, unit=unit)
    old = sc._peak_floor_any_unit(C, X, tl, 1.4)
    assert not old["ok"] or abs(old["cam_height"] / unit - 1.4) > 0.2          # what it was before
    m = sc.measure_floor_any_unit(C, X, tl, 1.4)
    assert m["ok"] and m["from"] == "floor plane" and m["cam_height"] / unit == pytest.approx(1.4, abs=0.08)
    assert m["floor_z"] / unit == pytest.approx(0, abs=0.08) and m["unit_guess"] * unit == pytest.approx(1, rel=0.07)


def test_a_floor_found_the_old_way_is_kept():
    for kw in ({}, {"mirror": 0.06}):                                          # also with a few reflections under it
        C, X, tl = room(np.random.default_rng(2), **kw)
        m = sc.measure_floor_any_unit(C, X, tl, 1.4)
        assert m["ok"] and "from" not in m and m["cam_height"] == pytest.approx(1.4, abs=0.03) and m["share_below"] < 0.12


def test_tilted_model():
    C, X, tl = room(np.random.default_rng(3), bob=0.1)
    a = np.radians(5)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = sc.floor_plane(C @ R.T, X @ R.T, tl)
    assert p["cam_height"] == pytest.approx(1.4, abs=0.08) and p["tilt_deg"] == pytest.approx(5, abs=1)


def test_no_points_below_the_camera():
    C, X, tl = room(np.random.default_rng(4))
    assert sc.floor_plane(C, X + [0, 0, 5], tl) is None and sc.floor_plane(C[:3], X, tl) is None


def test_walls_without_a_floor_give_only_a_guess():
    """The lower edge of the walls is flat too. It must not pass as a floor, but it is a good guess of the size."""
    C, X, tl = room(np.random.default_rng(5), floor=0, unit=4.0)
    m = sc.measure_floor_any_unit(C, X, tl, 1.4)
    assert not m["ok"] and m["unit_guess_from"] == "lowest points" and "floor not clear" in m["reason"]
    assert 0.8 < m["unit_guess"] * 4.0 < 1.25


def test_few_floor_points_under_the_path_are_enough():
    C, X, tl = room(np.random.default_rng(5), floor=60)
    m = sc.measure_floor_any_unit(C, X, tl, 1.4)
    assert m["ok"] and m["cam_height"] == pytest.approx(1.4, abs=0.08)


def test_walls_going_on_below_are_not_taken_for_a_mirrored_floor():
    """Walls alone look mirrored about any height. The real floor has no twin above, so it must not be cut off."""
    for floor in (60, 800):
        C, X, tl = room(np.random.default_rng(6), floor=floor)
        m = sc.measure_floor_any_unit(C, X, tl, 1.4)
        assert sc.mirror_floor(C, X) is None and not m.get("unsure") and m["cam_height"] == pytest.approx(1.4, abs=0.1)


@pytest.mark.parametrize("unit", [0.3, 1.0])
def test_lamps_in_a_polished_floor_are_not_the_floor(unit):
    """Two thirds of the path show the floor, all of it the lamps of the ceiling in it (2.7 m below): SlugTrails PS_2 came out 3.2 times
    too small without a warning, because the lamps were the clearer level."""
    rng = np.random.default_rng(7)
    t = np.linspace(0, 20, 200)
    C = np.c_[t, rng.normal(0, .02, 200), rng.normal(1.4, .02, 200)]
    lamps = np.c_[rng.uniform(0, 20, 400), rng.uniform(-.3, .3, 400), rng.normal(2.7, .01, 400)]
    walls = np.c_[rng.uniform(0, 20, 4000), np.where(rng.random(4000) < .5, -1.5, 1.5), rng.uniform(.3, 2.7, 4000)]
    floor = np.c_[rng.uniform(0, 13, 250), rng.uniform(-1, 1, 250), rng.normal(0, .01, 250)]
    X = np.concatenate([lamps, lamps[:300] * [1, 1, -1], walls, floor]) * unit
    C, tl = C * unit, np.full(len(X), 5)
    assert sc.path_floor(C, X)["cam_height"] / unit == pytest.approx(4.1, abs=.1)      # what is seen under the path
    m = sc.measure_floor_any_unit(C, X, tl, 1.4)
    assert m["ok"] and m["cam_height"] / unit == pytest.approx(1.4, abs=0.1)
    assert sc.mirrored_ceiling(C, X[:-250]) is None                                    # no floor seen: nothing says it is a reflection


def test_section_frame_flags_that_guess():
    from floorsplat.colmap import auto_place, model as cm
    C, X, tl = room(np.random.default_rng(5), floor=0)
    ims = {}
    for i, c in enumerate(C):                                                  # level cameras looking around
        a = i * 0.3
        R = np.array([[np.sin(a), -np.cos(a), 0], [0, 0, -1.0], [np.cos(a), np.sin(a), 0]])
        from scipy.spatial.transform import Rotation
        ims[i + 1] = cm.Image(i + 1, Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]], -R @ c, 1, f"{i:04d}.jpg")
    pts = {k: cm.Point3D(k, x, np.zeros(3, np.uint8), 0.5, np.array([[1, 0], [2, 0], [3, 0]], np.uint32)) for k, x in enumerate(X, 1)}
    _, rec = auto_place.section_frame(cm.Model({}, ims, pts))
    assert rec["scale_from"].startswith("none measured") and 0.8 < rec["scale"] < 1.25       # qa and merge warn on "none"


def test_a_street_seen_through_the_windows_does_not_make_the_floor_a_table():
    """Upper floor: a quarter of the points lie outside, metres under the floor. The right floor was thrown away."""
    rng = np.random.default_rng(2)
    C, X, tl = room(rng)
    n = len(X) // 3
    X = np.r_[X, np.c_[rng.uniform(-5, 11, n), rng.uniform(-40, -12, n), rng.uniform(-9, -1, n)]]
    m = sc.measure_floor_any_unit(C, X, np.full(len(X), 5), 1.4)
    assert m["ok"] and m["cam_height"] == pytest.approx(1.4, abs=0.03) and m["share_below"] < 0.12


def bridge(rng, unit=1.0):
    """A walk along a 2.5 m wide bridge (floor at 0, few points on it) over a hall whose well textured floor is 4 m lower."""
    n = 110
    C = np.c_[np.linspace(0, 16, n), rng.normal(0, .05, n), 1.4 + .03 * np.sin(np.arange(n) * .8)]
    side = np.where(rng.random(5000) < .5, -1, 1) * rng.uniform(3.5, 9, 5000)       # what the bridge does not hide
    P = [np.c_[rng.uniform(-2, 18, 5000), side, rng.normal(-4, .01, 5000)],
         np.c_[rng.uniform(-1, 17, 500), rng.uniform(-1.25, 1.25, 500), rng.normal(0, .01, 500)],
         np.c_[rng.uniform(-2, 18, 4000), np.where(rng.random(4000) < .5, -9, 9), rng.uniform(-4, 4, 4000)]]
    X = np.concatenate(P)
    return C * unit, X * unit, np.full(len(X), 5)


@pytest.mark.parametrize("unit", [0.3, 1.0, 3.0])
def test_bridge_above_a_hall(unit):
    C, X, tl = bridge(np.random.default_rng(1), unit)
    m = sc.measure_floor_any_unit(C, X, tl, 1.4)
    assert m["ok"] and not m.get("unsure") and m["cam_height"] / unit == pytest.approx(1.4, abs=0.08)


def test_stairs_take_the_height_above_the_step_underfoot():
    rng = np.random.default_rng(2)
    n = 110
    x = np.linspace(0, 10, n)
    C = np.c_[x, rng.normal(0, .05, n), 1.4 + .6 * x]
    s = rng.uniform(-1, 11, 4000)
    w = rng.uniform(-1, 11, 4000)
    X = np.r_[np.c_[s, rng.uniform(-1, 1, 4000), .6 * s + rng.normal(0, .03, 4000)],
              np.c_[w, np.where(rng.random(4000) < .5, -1, 1), .6 * w + rng.uniform(0, 3, 4000)]]
    m = sc.measure_floor_any_unit(C, X, np.full(len(X), 5), 1.4)
    assert m["ok"] and m["cam_height"] == pytest.approx(1.4, abs=0.12)


@pytest.mark.parametrize("share", [0.05, 0.15, 0.4])
def test_polished_floor_that_mirrors_the_room(share):
    """The mirrored ceiling lies as far under the floor as the real one above it, and passed as the floor."""
    rng = np.random.default_rng(3)
    C, X, tl = room(rng, floor=800, bob=0.1)
    X = np.r_[X, np.c_[rng.uniform(0, 6, 2500), rng.uniform(0, 5, 2500), rng.normal(2.6, .01, 2500)]]
    up = X[(X[:, 2] > .4) & (rng.random(len(X)) < share)] * [1, 1, -1]
    X = np.r_[X, up + rng.normal(0, .01, up.shape)]
    m = sc.measure_floor_any_unit(C, X, np.full(len(X), 5), 1.4)
    assert m["ok"] and m["cam_height"] == pytest.approx(1.4, abs=0.1)


def test_floor_seen_only_far_from_the_path_is_flagged():
    C, X, tl = bridge(np.random.default_rng(4))
    X = X[np.abs(X[:, 1]) > 3]                                                     # the bridge itself shows no points
    m = sc.measure_floor_any_unit(C, X, np.full(len(X), 5), 1.4)
    assert not m["ok"] or m.get("unsure")


def test_unsure_size_reaches_the_frame_and_qa(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS
    from floorsplat.colmap import auto_place, model as cm
    from floorsplat.stages import qa
    from floorsplat import schemas
    monkeypatch.setattr(auto_place, "measure_floor_any_unit", lambda C, X, tl, h: {
        "ok": True, "cam_height": 1.0, "floor_z": float(np.median(C[:, 2])) - 1.0, "unsure": "why"})
    R = np.array([[1, 0, 0], [0, 0, -1.0], [0, 1, 0]])
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    ims = {i: cm.Image(i, q, -R @ np.array([i * .1, 0, 1.0]), 1, f"{i:04d}.jpg") for i in range(1, 9)}
    _, rec = auto_place.section_frame(cm.Model({}, ims, {}))
    assert rec["size_unsure"] == "why" and rec["scale_from"] == "camera height"
    f = tmp_path / "layout.json"
    schemas.write_json(f, {"sections": {"a": {"source": "auto_frame", "frame": rec}}})
    res = {"gates": {}, "warnings": []}
    qa._placement(NS(layout_json=f, root=tmp_path), res)
    assert len(res["warnings"]) == 1 and "size may be off" in res["warnings"][0]
