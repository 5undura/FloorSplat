"""Captured room alone on the plan (placement.plan_search): the turn, the leg and the size come from the whole plan, and a
section that fits in more than one way says so. SlugTrails 12-24: 12 of 14 corridor sections were turned by 90 or 180 degrees."""

import numpy as np
import pytest
import test_layout_place as T

from floorsplat import placement
from floorsplat.colmap import layout_place as lp
from floorsplat.schemas import Plan, Room
from floorsplat.stages import merge

BOXES = {"main": (0, 0, 40, 2.4), "side": (28, 2.4, 30.2, 20)}          # an L-ish T: the side corridor starts at x = 28


def plan(*names):
    return Plan([Room(n, [(a, b), (c, b), (c, d), (a, d)]) for n, (a, b, c, d) in BOXES.items() if n in (names or BOXES)])


def filmed(monkeypatch, way, side=True):
    """Walk in a frame turned by 70 degrees and 12% too small, and that frame's error against the plan."""
    walls = [((0, 0), (40, 0)), ((0, 0), (0, 2.4)), ((40, 0), (40, 2.4)), ((0, 2.4), (28, 2.4)), ((30.2, 2.4), (40, 2.4)),
             ((28, 2.4), (28, 20)), ((30.2, 2.4), (30.2, 20)), ((28, 20), (30.2, 20))] if side else \
        [((0, 0), (40, 0)), ((0, 0), (0, 2.4)), ((40, 0), (40, 2.4)), ((0, 2.4), (40, 2.4))]
    S, rng = np.array(walls, float), np.random.default_rng(1)
    monkeypatch.setattr(T, "segments", lambda: S)
    P = np.concatenate([np.c_[a + (b - a) * rng.random((n := int(np.linalg.norm(b - a) * 30), 1)), rng.uniform(0, 2.6, n)] for a, b in S])
    m, G = T.film(rng, P, way, np.eye(4)), lp._sim(70, 0.88, (3, 4), np.zeros(2))
    C, X = np.array([i.center for i in m.images.values()]), np.array([p.xyz for p in m.points.values()])
    return C, C @ G[:3, :3].T + G[:3, 3], X @ G[:3, :3].T + G[:3, 3]


def place(C, X, pl, ids, **k):
    M, rec = placement.room_hint(C, np.repeat(np.eye(3)[None], len(C), 0), X, pl, ids, level=False, scale=1.0, h_cam=1.4 * 0.88,
                                 size_free=True, **k)
    return C @ M[:3, :3].T + M[:3, 3], rec


def test_an_opening_tells_which_way_round_a_corridor_is(monkeypatch):
    truth, C, X = filmed(monkeypatch, [(2, 1.2), (38, 1.2)])
    P, rec = place(C, X, plan(), ["main"])
    assert np.median(np.linalg.norm((P - truth)[:, :2], axis=1)) < 0.3, rec
    assert not rec["ambiguous"] and rec["size_from_plan"] == pytest.approx(1 / 0.88, abs=0.03)


def test_a_plain_corridor_is_reported_as_unsure(monkeypatch):
    truth, C, X = filmed(monkeypatch, [(2, 1.2), (38, 1.2)], side=False)
    _, rec = place(C, X, plan("main"), ["main"])
    assert rec["ambiguous"] and "turned 180 degrees" in rec["other"]
    lay = {"a": {"source": "room_hint", "room_hint": rec}, "b": {"source": "room_hint+seamimg", "room_hint": rec},
           "c": {"source": "auto_images", "room_hint": rec}, "d": {"source": "room_hint", "room_hint": {**rec, "ambiguous": False}}}
    assert "poor_fit" not in rec
    notes = merge.unsure_rooms(lay)
    assert len(notes) == 1 and notes[0].startswith("a: position in main not certain") and "turned 180 degrees" in notes[0]
    lay = {"d": {"source": "room_hint", "room_hint": {**rec, "ambiguous": False, "poor_fit": True, "fit": 0.31}}}
    assert "only 31% of its wall points" in merge.unsure_rooms(lay)[0]


def test_two_captured_corridors_but_one_registered_go_on_the_right_leg(monkeypatch):
    truth, C, X = filmed(monkeypatch, [(2, 1.2), (38, 1.2)])
    P, rec = place(C, X, plan(), ["main", "side"])
    assert np.median(np.linalg.norm((P - truth)[:, :2], axis=1)) < 0.3, rec
    assert rec["candidates"][0]["rooms"] == "main"


def test_size_stays_when_it_is_known(monkeypatch):
    _, C, X = filmed(monkeypatch, [(2, 1.2), (38, 1.2)])
    M, rec = placement.room_hint(C, np.repeat(np.eye(3)[None], len(C), 0), X, plan(), ["main"], level=False, scale=1 / 0.88)
    assert np.cbrt(np.linalg.det(M[:3, :3])) == pytest.approx(1 / 0.88) and "size_from_plan" not in rec


def test_rivals_in_words():
    f = [dict(score=s, yaw=y) for s, y in ((.8, 10), (.79, 190), (.78, 11), (.77, 101), (.5, 280))]
    assert placement.rivals(f, ["A", "A", "A", "B", "A"]) == ["turned 180 degrees", "moved along", "turned 90 degrees (in B)"]
