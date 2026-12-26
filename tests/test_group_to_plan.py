"""Floor plan + captured rooms: sections are joined by images first, then the joined group is placed on the plan
(merge.images_first, placement.group_to_plan). paper_e1 12-23: every room placed alone was metres and 90/180 deg off."""
import types
from pathlib import Path

import numpy as np
import pytest
from test_layout_place import ROOMS, film, room_walk, scene

from floorsplat import config, placement
from floorsplat.colmap import auto_place, layout_place as lp, model as cm, seam_register
from floorsplat.schemas import Plan, Room
from floorsplat.stages import merge

NAMES = ["corr", "r0", "r1", "r3"]


@pytest.fixture(scope="module")
def world():
    """Models filmed in one frame that is turned and 20% too large against the plan, and that frame -> plan."""
    rng = np.random.default_rng(5)
    P = scene(rng)
    T = lp._sim(143.0, 1.2, (4.0, -7.0), np.zeros(2))
    ways = {"corr": [(.8, 1), (19.2, 1), (.8, 1)], **{f"r{k}": room_walk(k) for k in (0, 1, 3)}}
    rooms = [Room("corr", [(0, 0), (20, 0), (20, 2), (0, 2)])] + \
        [Room(f"r{k}", [(a, 2), (b, 2), (b, 2 + d), (a, 2 + d)]) for k, (a, b, d, _) in enumerate(ROOMS)]
    return {n: film(rng, P, w, T) for n, w in ways.items()}, np.linalg.inv(T), Plan(rooms)


def cams(m):
    return np.array([im.center for im in m.images.values()])


def off(M, truth, m):
    C = cams(m)
    return float(np.linalg.norm((C @ M[:3, :3].T + M[:3, 3]) - (C @ truth[:3, :3].T + truth[:3, 3]), axis=1).max())


def parts(world, names):
    return [(n, cams(world[0][n]), np.array([p.xyz for p in world[0][n].points.values()]), [n]) for n in names]


def test_group_finds_turn_and_size(world):
    M, rec = placement.group_to_plan(parts(world, NAMES), world[2])
    assert all(off(M, world[1], world[0][n]) < 0.2 for n in NAMES), rec
    assert rec["scale"] == pytest.approx(1 / 1.2, abs=0.02) and not rec["ambiguous"]
    assert min(v for k, v in rec["in_room"].items() if k != "corr") > 0.5


def test_group_needs_a_captured_room(world):
    M, rec = placement.group_to_plan([(n, C, X, []) for n, C, X, _ in parts(world, NAMES)], world[2])
    assert M is None and "captured room" in rec["reason"]


def run(world, monkeypatch, got, layout, size=None, **over):
    """size: what the vote of all sections (placement.common_size) says; None = not clear."""
    models, truth, plan = world
    pr = types.SimpleNamespace(cfg=config.parse({"sections": [{"name": n} for n in NAMES], "merge": over}), merged=Path("m"))
    monkeypatch.setattr(placement, "common_size", lambda units, plan: (size, {"units": len(units), "size": size, "reason": "-"}))
    monkeypatch.setattr(seam_register, "section_source", lambda n, p: seam_register.Source(n, Path(n), Path(n)))
    monkeypatch.setattr(cm, "read_model", lambda d: models[Path(d).name])
    monkeypatch.setattr(merge, "_walls_frame", lambda *a: None)
    seen, again = {}, []
    monkeypatch.setattr(auto_place, "place", lambda names, *a, **k: seen.update(names=names, **k) or got)

    def hint(pr, sec, paths, plan, log, h_cam=None, size_free=None):
        again.append((sec, round(h_cam, 2)))
        return np.eye(4) * 2, {"rooms": [sec]}
    monkeypatch.setattr(merge, "room_hint_section", hint)
    notes = []
    merge.images_first(NAMES, {n: (n, n) for n in NAMES}, layout, plan, pr, notes)
    return seen, again, notes


def hinted(world, turn=None):
    """Captured-room placements; turn = section put 180 degrees around the middle of its room."""
    H = lambda n: world[1] if n != turn else lp._sim(180.0, 1.0, (0, 0), np.array([3.0, 4.5])) @ world[1]
    return {n: {"matrix": H(n), "source": "room_hint", "room_hint": {"rooms": [n]}} for n in NAMES}


def test_joined_sections_replace_the_captured_room_placements(world, monkeypatch):
    got = {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
           "r0": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r1": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r3": {"matrix": np.eye(4), "source": "auto_beside"}}
    lay = hinted(world, turn="r0")
    _, again, notes = run(world, monkeypatch, got, lay)
    assert all(off(lay[n]["matrix"], world[1], world[0][n]) < 0.25 for n in ("corr", "r0", "r1"))
    assert lay["r0"]["source"] == "auto_images" and lay["r0"]["room_hint"] == {"rooms": ["r0"]} and not notes
    # the room no image joined is placed by its captured room again, with the group's camera height
    assert again == [("r3", pytest.approx(1.4 / 1.2, abs=0.03))] and lay["r3"]["source"] == "room_hint"


@pytest.mark.parametrize("unsure", [{"ambiguous": True, "other": ["moved along"]}, {"fit": 0.44}])
def test_an_unsure_size_is_not_passed_on(world, monkeypatch, unsure):
    """SlugTrails: two joined sections shrunk to 0.75 on the plan (44% of the wall points, "moved along" as good) made all others small."""
    real = placement.group_to_plan
    monkeypatch.setattr(placement, "group_to_plan", lambda *a, **k: (lambda M, r: (M, {**r, **unsure}))(*real(*a, **k)))
    got = {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
           "r0": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r1": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r3": {"matrix": np.eye(4), "source": "auto_beside"}}
    lay = hinted(world)
    _, again, notes = run(world, monkeypatch, got, lay)
    assert not again and np.allclose(lay["r3"]["matrix"], world[1]) and lay["r0"]["source"] == "auto_images"
    assert ("moved along" if "other" in unsure else "only 44%") in notes[0]


def test_the_size_all_agree_on_is_used_for_the_group_and_the_others(world, monkeypatch):
    """SlugTrails: two joined sections were shrunk to 0.69 and 0.75 on the plan, while all sections together said 1.08 and 1.13."""
    got = {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
           "r0": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r1": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r3": {"matrix": np.eye(4), "source": "auto_beside"}}
    real, sizes = placement.group_to_plan, []
    monkeypatch.setattr(placement, "group_to_plan", lambda *a, **k: sizes.append(k.get("sizes")) or real(*a, **k))
    lay = hinted(world)
    _, again, _ = run(world, monkeypatch, got, lay, size=0.8)
    assert sizes[0] == pytest.approx([0.8 * k for k in placement.NEAR_SIZE]) and again == [("r3", pytest.approx(1.4 * 0.8, abs=0.01))]
    assert all(off(lay[n]["matrix"], world[1], world[0][n]) < 0.25 for n in ("corr", "r0", "r1"))
    # nothing joined: the sections on their own take the common size too
    lay, alone = hinted(world), {n: {"matrix": np.eye(4), "source": "auto_beside"} for n in NAMES}
    assert [n for n, _ in run(world, monkeypatch, alone, lay, size=0.8)[1]] == NAMES
    # a size that is known is not voted on
    assert not run(world, monkeypatch, alone, hinted(world), size=0.8, room_hint_cam_height=1.3)[1]
    assert not run(world, monkeypatch, alone, hinted(world), size=0.8, room_hint_common_size=False)[1]


def test_common_size_of_sections_with_the_same_wrong_guess(monkeypatch):
    """Each alone fits as well at a size of its own; together one is left. With two, or when one alone decides, there is no answer."""
    at = {1.0: 0.2, 1.127: 0.7}
    def search(parts, plan, sizes, size_cost):
        own = {0: 0.726, 1: 0.923, 2: 1.377}.get(int(parts[0][0][0, 0]))
        return [{"score": 0.7 if sizes[0] == own else at.get(sizes[0], 0.1) - (parts[0][0][0, 1])}]
    monkeypatch.setattr(placement, "plan_search", search)
    unit = lambda k, off=0.0: [(np.array([[k, off]]), np.zeros((40, 2)), ["c"])]
    s, rec = placement.common_size([unit(0), unit(1), unit(2)], None)
    assert s == 1.127 and rec["applied"]
    assert placement.common_size([unit(0), unit(1)], None)[0] is None
    s, rec = placement.common_size([unit(0, 0.65), unit(1, 0.65), unit(3)], None)
    assert s is None and "one section" in rec["reason"]


def test_a_section_without_a_room_is_placed_with_the_group(world, monkeypatch):
    """No captured room chosen for r3: its images join it, the rooms of the others put the group on the plan."""
    got = {n: {"matrix": np.eye(4), "source": "auto_images" if n != "corr" else "auto_frame"} for n in NAMES}
    lay = hinted(world)
    del lay["r3"]
    run(world, monkeypatch, got, lay)
    assert off(lay["r3"]["matrix"], world[1], world[0]["r3"]) < 0.25


def test_a_room_joined_at_a_look_alike_door_keeps_its_captured_room(world, monkeypatch):
    wrong = lp._sim(0.0, 1.0, tuple(1.2 * (lp._sim(143, 1, (0, 0), np.zeros(2))[:2, :2] @ [9.0, 0])), np.zeros(2))
    got = {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
           "r0": {"matrix": wrong, "source": "auto_images", "ref": "corr"},          # 9 m along the corridor
           "r1": {"matrix": np.eye(4), "source": "auto_images", "ref": "corr"},
           "r3": {"matrix": np.eye(4), "source": "auto_images", "ref": "r1"}}
    lay = hinted(world)
    run(world, monkeypatch, got, lay)
    assert lay["r0"]["source"] == "room_hint" and "captured room" in lay["r0"]["images_first"]["reason"]
    assert all(off(lay[n]["matrix"], world[1], world[0][n]) < 0.25 for n in ("corr", "r1", "r3"))


def test_one_wrong_join_does_not_take_a_right_one_with_it(world, monkeypatch):
    """SlugTrails 12-24: c joined a look-alike corridor, pulled the group off the plan, and the right one (b) was thrown out too."""
    wrong = lp._sim(90.0, 1.0, (6.0, 0), np.zeros(2))
    got = {"r0": {"matrix": np.eye(4), "source": "auto_frame"},
           "r1": {"matrix": np.eye(4), "source": "auto_images", "ref": "r0"},
           "corr": {"matrix": wrong, "source": "auto_images", "ref": "r1"}}
    lay = hinted(world)
    run(world, monkeypatch, got, lay)
    assert lay["corr"]["source"] == "room_hint" and "captured room" in lay["corr"]["images_first"]["reason"]
    assert lay["r1"]["source"] == "auto_images" and all(off(lay[n]["matrix"], world[1], world[0][n]) < 0.25 for n in ("r0", "r1"))


def test_sections_in_plan_coordinates_stay_and_are_what_rooms_attach_to(world, monkeypatch):
    lay = hinted(world)
    lay["corr"] = {"matrix": world[1], "source": "floorplan"}
    got = {"r0": {"matrix": world[1], "source": "auto_images", "ref": "corr"},
           **{n: {"matrix": np.eye(4), "source": "auto_beside"} for n in ("r1", "r3")}}
    seen, again, _ = run(world, monkeypatch, got, lay)
    assert seen["names"] == ["r0", "r1", "r3"] and list(seen["placed"]) == ["corr"]
    assert lay["corr"]["source"] == "floorplan" and "plan_fit" not in lay["r0"] and lay["r0"]["source"] == "auto_images"
    assert lay["r1"]["source"] == "room_hint" and not again


def test_nothing_joined_changes_nothing(world, monkeypatch):
    lay = hinted(world)
    before = {n: dict(e) for n, e in lay.items()}
    run(world, monkeypatch, {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
                             "r0": {"matrix": np.eye(4), "source": "auto_beside"}}, lay)
    assert all(lay[n]["source"] == "room_hint" and np.array_equal(lay[n]["matrix"], before[n]["matrix"]) for n in NAMES)
