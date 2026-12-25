"""scale.known_length (tape measurements) + cross-section scale consistency check (colmap/known_length.py,
merge.scale_correction, 12-04 N5)."""
import numpy as np
import pytest

from floorsplat import config, plyio, schemas
from floorsplat.colmap import known_length as kl
from floorsplat.project import Project
from floorsplat.schemas import parse_plan
from floorsplat.walls import planes as wp
from floorsplat.walls.plan_align import apply_to_plane
from test_c_merge import put_train, run_merge, splats_at
from test_n_scale_auto import _space


def box_planes(w=3.4, h=2.7, k=1.0, cx=5.0, room="A"):
    plan = parse_plan({"version": 1, "units": "m", "rooms": [
        {"id": room, "box": {"center": [cx, 0], "size": [14, w]}, "floor_z": 0, "ceiling_z": h}], "doors": []})
    pl = wp.planes_from_plan(plan)
    if k != 1.0:
        pl = [apply_to_plane(np.diag([k, k, k, 1.0]), p) for p in pl]
    return pl


def test_measure_box():
    pl = box_planes()
    w = kl.corridor_width(pl, (5.0, 0.3))
    assert w["value"] == pytest.approx(3.4, abs=1e-6) and len(w["ids"]) == 2
    assert kl.ceiling_height(pl, (5.0, 0.0))["value"] == pytest.approx(2.7, abs=1e-6)
    assert kl.corridor_width(pl, (5.0, 5.0)) is None                    # outside the room


def test_measure_and_combine():
    sp = {"a": box_planes(k=1.1)}
    ref = {"a": (5.0, 0.0)}
    items = [kl.measure({"kind": "corridor_width", "value_m": 3.4}, sp, ref, 1.0),
             kl.measure({"kind": "ceiling_height", "value_m": 2.7, "where": [4.0, 0.2]}, sp, ref, 1.0),
             kl.measure({"kind": "points", "value_m": 2.0, "where": [[0, 0, 0], [2.2 * 1.25, 0, 0]],
                         "building_factor": 1.25}, sp, ref, 1.0)]
    assert [it["k"] for it in items] == pytest.approx([1.1, 1.1, 1.1], rel=1e-5)
    c = kl.combine(items)
    assert c["factor"] == pytest.approx(1 / 1.1, rel=1e-5) and c["max_resid_pct"] < 0.01
    assert items[0]["after_m"] == pytest.approx(3.4, abs=1e-3)
    no = kl.measure({"kind": "door_height", "value_m": 2.0, "model_m": 2.2}, sp, ref, 1.1)
    assert no["model_m"] == pytest.approx(2.0) and "warn" in no                # no building_factor -> current value 1.1
    bad = kl.measure({"kind": "corridor_width", "value_m": 3.4, "section": "a"}, {"a": []}, ref, 1.0)
    assert "error" in bad and kl.combine([bad]) is None


def test_corridor_width_where_walls_come_in_pieces():
    """Doors and pillars: no wall pair at the middle of the section, but further along the walk."""
    pl = [p for p in box_planes(w=1.6) if p.kind == "wall"]
    long = [p for p in pl if p.size[0] > 5]
    assert len(long) == 2
    for p in long:                                                    # 14 m walls, each cut to 5 m at its own end
        p.size = (5.0, p.size[1])
    walk = np.stack([np.linspace(-2, 12, 60), np.zeros(60)], 1)
    e = {"kind": "corridor_width", "value_m": 1.6, "section": "a"}
    here = [kl.corridor_width(pl, xy) for xy in walk]
    bad = kl.measure(e, {"a": pl}, {"a": (5.0, 0.0)}, 1.0, {"a": walk})
    assert not any(here) and "ceiling height instead" in bad["error"]             # never face each other: still not measurable
    long[1].size = (9.5, long[1].size[1])
    assert kl.corridor_width(pl, (5.0, 0.0)) is None
    ok = kl.measure(e, {"a": pl}, {"a": (5.0, 0.0)}, 1.0, {"a": walk})
    assert ok["model_m"] == pytest.approx(1.6, abs=1e-6)
    assert "error" in kl.measure({**e, "section": None}, {"a": pl}, {"a": (5.0, 0.0)}, 1.0, {"a": walk})


def test_validate():
    names = {"a"}
    assert kl.validate([], names) == [] and kl.validate(None, names) == []
    assert kl.validate([{"kind": "corridor_width", "value_m": 2.4, "section": "a", "where": [1, 2]}], names) == []
    bad = [{"kind": "width", "value_m": 2}, {"kind": "ceiling_height", "value_m": -1},
           {"kind": "door_height", "value_m": 2.0}, {"kind": "points", "value_m": 1.0},
           {"kind": "ceiling_height", "value_m": 2.6, "section": "zz"}, {"kind": "ceiling_height", "value_m": 2.6, "x": 1}]
    errs = kl.validate(bad, names)
    assert len(errs) == 6
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "scale": {"known_length": bad[:1]}})
    cfg = config.parse({"sections": [{"name": "a", "video": "a.mp4"}],
                        "scale": {"known_length": [{"kind": "ceiling_height", "value_m": 2.65}]}})
    assert cfg.scale.known_length[0]["value_m"] == 2.65 and cfg.scale.consistency_tol == 0.02


def test_consistency():
    sp = {"corridor1": box_planes(h=2.70), "corridor2": box_planes(h=2.71, cx=20.0, room="B")}
    ref = {"corridor1": (5.0, 0.0), "corridor2": (20.0, 0.0)}
    ok = kl.consistency(sp, ref)
    assert ok["warn"] is None and ok["spread_pct"]["ceiling_height"] < 1 and "corridor_width" in ok["spread_pct"]
    sp["corridor2"] = box_planes(w=3.6, h=2.85, cx=20.0, room="B")
    bad = kl.consistency(sp, ref)
    assert "ceiling height" in bad["warn"] and "corridor width" in bad["warn"]
    assert bad["warn"].count("fine if the rooms really differ in height") == 1       # rooms may; one corridor's width does not
    rooms = kl.consistency({"room3": box_planes(w=6.0), "corridor1": box_planes(cx=20.0, room="B")},
                           {"room3": (5.0, 0.0), "corridor1": (20.0, 0.0)})
    assert "corridor_width" not in rooms["spread_pct"]                     # room widths are not compared with corridors


def _with_planes(tmp_path, src, known=None, k=1.3):
    pr = _space(tmp_path, src)
    sec = pr.section("a")
    pl = box_planes(k=k)
    schemas.write_json(sec.planes_json, {"version": 1, "planes": [wp.plane_to_json(p) for p in pl],
                                         "fit": [{"id": p.id, "source": "fit"} for p in pl]})
    if known is not None:
        import yaml
        y = {"sections": [{"name": "a", "video": "a.mp4"}], "scale": {"known_length": known}}
        (pr.root / "project.yaml").write_text(yaml.safe_dump(y, allow_unicode=True), encoding="utf-8")
        pr = Project(pr.root)
    P = np.random.default_rng(0).uniform([0, -1, 0], [10, 1, 2.5], (300, 3))
    put_train(pr, "a", splats_at(P))
    return pr, P


@pytest.mark.parametrize("src", ["estimated", "measured"])
def test_merge_known_length_first(tmp_path, src):
    """With tape measurements, use them regardless of camera height (1.3) and floor-plan source (model corridor width
    3.4 x 1.2 = 4.08, measured 3.4 -> x1/1.2)."""
    pr, P = _with_planes(tmp_path, src, [{"kind": "corridor_width", "value_m": 3.4}], k=1.2)
    res, logs = run_merge(pr)
    assert res.ok, res.message
    sc = schemas.read_json(pr.layout_json)["scale"]
    assert sc["applied"] and sc["source"] == "known_length"
    assert sc["factor"] == pytest.approx(1 / 1.2, rel=1e-4)
    it = sc["known_length"]["items"][0]
    assert it["model_m"] == pytest.approx(3.4 * 1.2, rel=1e-4) and abs(it["resid_pct"]) < 0.01
    np.testing.assert_allclose(plyio.read(pr.building_ply).xyz, P / 1.2, atol=1e-4)
    assert any("tape measurement" in m for m in logs)


def test_merge_known_length_unmeasurable_falls_back(tmp_path):
    pr, P = _with_planes(tmp_path, "estimated", [{"kind": "corridor_width", "value_m": 3.4, "where": [5.0, 30.0]}])
    res, _ = run_merge(pr)
    assert res.ok
    sc = schemas.read_json(pr.layout_json)["scale"]
    # camera-height method unchanged
    assert sc["applied"] and sc.get("source") != "known_length" and "known_warn" in sc
    assert "error" in sc["known_length"]["items"][0]


def test_merge_without_known_length_unchanged(tmp_path):
    pr, P = _with_planes(tmp_path, "estimated")
    res, _ = run_merge(pr)
    sc = schemas.read_json(pr.layout_json)["scale"]
    assert sc["applied"] and "known_length" not in sc
    con = sc["consistency"]
    assert con["ceiling_height"]["a"] == pytest.approx(2.7 * 1.3 * sc["factor"], rel=1e-4)   # measured at final size


def test_corridor_by_shape_not_name():
    """P14-8: a long narrow section is a corridor whatever its name; a wide room named 'hall' is not."""
    long_narrow, wide = box_planes(w=3.0), box_planes(w=8.0)
    assert kl.is_corridor("section1", long_narrow, (5.0, 0.0))
    assert not kl.is_corridor("hall_main", wide, (5.0, 0.0))
    assert kl.is_corridor("corridor1") and not kl.is_corridor("room3")             # no planes: by name
    out = kl.consistency({"s1": box_planes(h=2.7), "s2": box_planes(w=3.6, h=2.7, cx=20.0, room="B")},
                         {"s1": (5.0, 0.0), "s2": (20.0, 0.0)})
    assert set(out["corridor_width"]) == {"s1", "s2"}


def test_room_aspect():
    from floorsplat.placement import room_aspect
    plan = parse_plan({"version": 1, "units": "m", "rooms": [
        {"id": "a", "box": {"center": [0, 0], "size": [14, 3], "yaw_deg": 30}, "floor_z": 0, "ceiling_z": 2.7},
        {"id": "b", "box": {"center": [0, 9], "size": [5, 4]}, "floor_z": 0, "ceiling_z": 2.7}], "doors": []})
    assert room_aspect(plan.rooms[0]) == pytest.approx(14 / 3, rel=0.01)
    assert room_aspect(plan.rooms[1]) < 2.5


def test_corridor_width_does_not_take_the_room():
    """12-23: without section, a 2.4 m corridor filmed with a 6 m room was "measured" as their median, 4.2 m."""
    sp = {"corridor": box_planes(w=2.4), "room": box_planes(w=6.0, cx=20.0, room="B")}
    ref = {"corridor": (5.0, 0.0), "room": (20.0, 0.0)}
    it = kl.measure({"kind": "corridor_width", "value_m": 2.4}, sp, ref, 1.0)
    assert it["k"] == pytest.approx(1.0, abs=1e-6) and "room" not in it["how"]
    only = kl.measure({"kind": "corridor_width", "value_m": 6.0}, {"room": sp["room"]}, ref, 1.0)
    assert only["k"] == pytest.approx(1.0, abs=1e-6)                    # nothing corridor-shaped: as before


@pytest.mark.parametrize("entry", [{"kind": "points", "value_m": 2.0, "where": [[0, 0], [1.6, 0]]},
                                   {"kind": "door_height", "value_m": 2.0, "model_m": 1.6}])
def test_merging_again_keeps_the_size(tmp_path, entry):
    """12-23: without building_factor, a length read off building.ply was divided by the factor it had made itself, so
    every further merge made the building 1.25x larger while the log said +0.0%."""
    pr, P = _with_planes(tmp_path, "measured", [entry], k=1.0)
    for _ in range(3):
        assert run_merge(pr)[0].ok
        sc = schemas.read_json(pr.layout_json)["scale"]
        assert sc["factor"] == pytest.approx(1.25, rel=1e-4)
    known = pr.cfg.scale.known_length                     # read again off the new building.ply: a new entry
    known[0] = {"kind": "points", "value_m": 2.2, "where": [[0, 0], [2.0, 0]]}
    assert run_merge(pr)[0].ok
    assert schemas.read_json(pr.layout_json)["scale"]["factor"] == pytest.approx(1.25 * 1.1, rel=1e-4)


def test_a_length_added_after_the_merge_is_used_by_the_next_run(tmp_path):
    from floorsplat.stages.base import StageContext
    from floorsplat.stages.merge import Merge
    pr, _ = _with_planes(tmp_path, "measured", k=1.2)
    done = lambda: Merge().is_done(StageContext(pr, None, None, lambda m: None))
    assert run_merge(pr)[0].ok and done()
    pr.cfg.scale.known_length = [{"kind": "corridor_width", "value_m": 3.4}]
    assert not done() and run_merge(pr)[0].ok and done()
    pr.cfg.scale.known_length = [{"kind": "corridor_width", "value_m": 3.5}]
    assert not done() and run_merge(pr)[0].ok and done()
    pr.cfg.scale.known_length = []
    assert not done() and run_merge(pr)[0].ok and done()
