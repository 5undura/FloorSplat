"""Sections that touch each other but not the first one: joined into pieces of their own (auto_place.place), kept together by
merge (split, plan, layout.json, hand placement), qa and link. SlugTrails E2_2: b and f share a view, the first section none."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import test_group_to_plan as tg
from test_group_to_plan import world  # noqa: F401  (fixture)
from test_z_merge_review import _merge, _project

from floorsplat import schemas
from floorsplat.colmap import auto_place, model as cm, seam_register as sr, sfm_link
from floorsplat.colmap.runner import ToolResult
from floorsplat.project import Project
from floorsplat.stages import merge as mg, qa


def shift(x, y=0.0):
    M = np.eye(4)
    M[:2, 3] = x, y
    return M


def fake_align(join, calls):
    """join: {(A, B): (S, images at least needed)}; every pair of sections is refused otherwise."""
    def align(exe, a, b, MA, MB, work, opts, *args, **k):
        calls.append((b.name, a.name, opts.select, opts.max_images))
        S, need = join.get((a.name, b.name), (None, 0))
        if S is None or opts.max_images < need:
            return None, {"applied": False, "reason": "no overlap"}
        return S, {"ref": a.name, "applied": True, "inliers": 30, "registered_b": 30, "resid_cm": {"rms": 1.0}}
    return align


def run(monkeypatch, tmp_path, names, join, **kw):
    C = np.array([[x, 0.0, 1.4] for x in np.linspace(0, 6, 7)])
    m = cm.Model({}, {i: cm.Image(i, np.array([1.0, 0, 0, 0]), -c, 1, f"{i}.jpg") for i, c in enumerate(C, 1)}, {})
    monkeypatch.setattr(auto_place.cmodel, "read_model", lambda d: m)
    calls, logs = [], []
    monkeypatch.setattr(sr, "align_pair", fake_align(join, calls))
    out = auto_place.place(names, {n: sr.Source(n, Path(n), Path(n)) for n in names}, "colmap", tmp_path,
                           sr.Opts(max_images=60), given={n: (np.eye(4), 1.0) for n in names}, layout=False, dense=150,
                           log=logs.append, **kw)
    x = {n: (C @ o["matrix"][:3, :3].T + o["matrix"][:3, 3])[:, 0] for n, o in out.items()}
    return out, calls, logs, x


def test_sections_apart_from_the_first_are_joined_to_each_other(monkeypatch, tmp_path):
    Sbf, Sfg = shift(1, 2), shift(-3, 1)
    out, calls, logs, x = run(monkeypatch, tmp_path, ["a", "b", "d", "f", "g", "h"], {("b", "f"): (Sbf, 0), ("f", "g"): (Sfg, 150)})
    assert out["a"]["source"] == "auto_frame" and out["b"]["source"] == "auto_beside"
    assert out["f"]["source"] == "auto_images" and out["f"]["ref"] == "b" and out["g"]["ref"] == "f" and out["g"]["search"] == "dense"
    assert all(out[n]["beside_group"] == ["b", "f", "g"] for n in "bfg") and "beside_group" not in {*out["d"], *out["h"], *out["a"]}
    # the piece is moved as one, and nothing overlaps
    np.testing.assert_allclose(out["f"]["matrix"], out["b"]["matrix"] @ Sbf)
    np.testing.assert_allclose(out["g"]["matrix"], out["b"]["matrix"] @ Sbf @ Sfg)
    piece = np.concatenate([x[n] for n in "bfg"])
    assert piece.min() == pytest.approx(x["a"].max() + auto_place.GAP)
    assert x["d"].min() == pytest.approx(piece.max() + auto_place.GAP) and x["h"].min() > x["d"].max()
    # one warning per piece, naming who is joined; no pair searched again the other way round
    assert [n for n in out if out[n].get("warning")] == ["b", "d", "h"]
    assert "joined with f, g" in out["b"]["warning"] and "f, g will follow" in out["b"]["warning"]
    seen = {(c[0], c[1], c[3]) for c in calls}               # (the same search again reuses its result.json)
    assert len({(frozenset(s[:2]), s[2]) for s in seen}) == len(seen)
    assert any("b + f + g joined into one piece" in s for s in logs)
    assert {t["ref"] for t in out["h"]["tried"]} == {"a", "b", "f", "d"}          # by the first search


def test_one_section_apart_needs_no_more_searches(monkeypatch, tmp_path):
    out, calls, _, _ = run(monkeypatch, tmp_path, ["a", "b", "c"], {("a", "b"): (shift(1), 0)})
    assert out["c"]["source"] == "auto_beside" and "beside_group" not in out["c"]
    assert out["c"]["warning"].startswith("no overlapping images with any placed section")
    assert len(calls) == 1 + 2 + 2                          # b against a; c against both, twice


def test_pieces_next_to_a_hand_placed_section(monkeypatch, tmp_path):
    out, _, _, x = run(monkeypatch, tmp_path, ["a", "c", "f"], {("c", "f"): (shift(1), 0)},
                       placed={"b": (shift(40), sr.Source("b", Path("b"), Path("b")))}, anchor="a")
    assert out["a"]["source"] == "auto_frame" and out["f"]["ref"] == "c" and out["c"]["beside_group"] == ["c", "f"]
    assert x["c"].min() == pytest.approx(46 + auto_place.GAP)


def test_merge_keeps_a_piece_together(tmp_path, monkeypatch):
    S = shift(1.0, 2.0)
    calls = []
    monkeypatch.setattr(sr, "align_pair", fake_align({("b", "c"): (S, 0)}, calls))
    pr = _project(tmp_path, ("a", "b", "c"))
    assert _merge(pr).ok
    lay = schemas.read_json(pr.layout_json)["sections"]
    assert lay["b"]["source"] == "auto_beside" and lay["b"]["beside_group"] == lay["c"]["beside_group"] == ["b", "c"]
    assert lay["b"]["seam_image_align"]["reason"].startswith("beside")
    # split between the two, not against the section they are only put beside
    assert lay["b"]["split"]["applied"] and lay["c"]["split"]["applied"] and "split" not in lay["a"]
    r = {"gates": {}, "warnings": []}
    qa._placement(Project(pr.root), r)
    assert r["placed_beside"] == ["b", "c"] and "b + c are joined to each other: move only b" in r["warnings"][0]
    # moved by hand: the other one follows
    d = schemas.read_json(pr.layout_json)
    d["sections"]["b"]["source"] = "manual"
    d["sections"]["b"]["matrix_4x4"][1][3] += 4.0
    schemas.write_json(pr.layout_json, d)
    assert _merge(pr).ok
    new = schemas.read_json(pr.layout_json)["sections"]
    B = np.array(new["b"]["matrix_4x4"])
    np.testing.assert_allclose(B, d["sections"]["b"]["matrix_4x4"])
    np.testing.assert_allclose(np.array(new["c"]["matrix_4x4"]), B @ S, atol=1e-6)
    assert new["b"]["source"] == "manual" and "beside_group" not in new["c"]


def test_a_piece_is_placed_on_the_floor_plan(world, monkeypatch):  # noqa: F811
    """r0 + r1 joined, the corridor joined to nothing: the two go on the plan as one, the rest by captured room."""
    got = {"corr": {"matrix": np.eye(4), "source": "auto_frame"},
           "r0": {"matrix": shift(50), "source": "auto_beside", "beside_group": ["r0", "r1"], "warning": "w"},
           "r1": {"matrix": shift(50), "source": "auto_images", "ref": "r0", "beside_group": ["r0", "r1"]},
           "r3": {"matrix": shift(90), "source": "auto_beside", "warning": "w"}}
    lay = tg.hinted(world, turn="r0")
    _, again, _ = tg.run(world, monkeypatch, got, lay)
    assert all(tg.off(lay[n]["matrix"], world[1], world[0][n]) < 0.3 for n in ("r0", "r1"))
    assert lay["r0"]["source"] == "auto_frame" and lay["r1"]["source"] == "auto_images"
    assert not any(k in lay[n] for n in ("r0", "r1") for k in ("beside_group", "warning"))
    assert sorted(n for n, _ in again) == ["corr", "r3"] and lay["corr"]["source"] == lay["r3"]["source"] == "room_hint"


def test_link_order_goes_through_a_piece_along_its_contacts():
    C = [{"a": "a", "b": "b"}, {"a": "a", "b": "b"}, {"a": "c", "b": "e"}, {"a": "e", "b": "d"}]
    assert sfm_link.link_order(list("abcde"), C) == ("a", ["a", "b", "c", "e", "d"], ["c", "e", "d"])


def test_link_moves_a_piece_as_one():
    start = {"a": np.eye(4), "b": shift(20), "f": shift(22)}
    cur = {"a": np.eye(4), "b": shift(3, 5)}
    c = [{"a": "b", "b": "f"}]
    np.testing.assert_allclose(sfm_link.with_mate("f", c, ["b", "f"], cur, start), shift(5, 5))
    np.testing.assert_allclose(sfm_link.with_mate("f", c, [], cur, start), start["f"])          # placed by merge: stays
    np.testing.assert_allclose(sfm_link.with_mate("f", [], ["b", "f"], cur, start), start["f"])


def test_layout_json_is_plain_json(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "align_pair", fake_align({("b", "c"): (shift(1.0), 0)}, []))
    pr = _project(tmp_path, ("a", "b", "c"))
    assert _merge(pr).ok and mg.beside_pieces(json.loads(pr.layout_json.read_text(encoding="utf-8"))["sections"]) == [["b", "c"]]


def test_features_of_a_section_are_extracted_once(tmp_path, monkeypatch):
    """Extraction was most of the time of a search on a CPU, and was done again for every pair."""
    names = [f"f_{i}.jpg" for i in range(8)]
    cam = cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))
    src = {}
    for s in "abc":
        d = tmp_path / s
        (d / "images").mkdir(parents=True)
        for n in names:
            (d / "images" / n).write_bytes(s.encode())
        cm.write_model(cm.Model({1: cam}, {i: cm.Image(i, np.array([1.0, 0, 0, 0]), np.array([-i, 0.0, 0]), 1, n)
                                           for i, n in enumerate(names, 1)}, {}), d / "m")
        src[s] = sr.Source(s, d / "m", d / "images")
    calls, seen = [], []

    def rows(db):
        with closing(sqlite3.connect(str(db))) as c:
            return c.execute("SELECT name, camera_id FROM images").fetchall()

    def add(db, imgs):
        with closing(sqlite3.connect(str(db))) as c, c:
            c.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY, model, width, height, params, prior_focal_length)")
            c.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT UNIQUE, camera_id)")
            k = c.execute("INSERT INTO cameras (model, width, height) VALUES (1, 64, 48)").lastrowid
            c.executemany("INSERT INTO images (name, camera_id) VALUES (?, ?)", [(n, k) for n in imgs])

    def colmap(args, **kw):
        calls.append(args[1])
        opt = dict(zip(args[2::2], args[3::2]))
        if args[1] == "feature_extractor":
            add(opt["--database_path"], sorted(p.name for p in Path(opt["--image_path"]).iterdir()))
        elif args[1] == "database_merger":
            for k in "12":
                add(opt["--merged_database_path"], [n for n, _ in rows(opt[f"--database_path{k}"])])
        else:                                        # matching: far enough, the database is complete
            seen.append(rows(opt["--database_path"]))
            return ToolResult(1)
        return ToolResult(0)
    monkeypatch.setattr(sr.runner, "run", colmap)
    opts = sr.Opts(select="even", max_images=6, features=tmp_path / "feat")
    for b in "bc":
        assert "matches_importer failed" in sr.align_pair("colmap", src["a"], src[b], np.eye(4), np.eye(4), tmp_path / b / "w", opts)[1]["reason"]
    assert calls.count("feature_extractor") == 3 and calls.count("database_merger") == 2         # a, b, c once each
    assert all(sorted(n[:3] for n, _ in r) == ["a__"] * 6 + ["b__"] * 6 and len({c for _, c in r}) == 2 for r in seen)
    sr.align_pair("colmap", src["a"], src["b"], np.eye(4), np.eye(4), tmp_path / "w2", sr.Opts(select="even", max_images=6))
    assert calls.count("feature_extractor") == 5 and seen[-1][0][0].startswith("a__")


@pytest.mark.parametrize("tape", [False, True])
def test_a_guessed_size_asks_for_a_tape_length_only_without_one(monkeypatch, tmp_path, tape):
    monkeypatch.setattr(auto_place, "section_frame", lambda m, h: (np.eye(4), {"scale_from": "camera step", "scale": 1.0}))
    logs = []
    m = cm.Model({}, {1: cm.Image(1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "1.jpg")}, {})
    monkeypatch.setattr(auto_place.cmodel, "read_model", lambda d: m)
    auto_place.place(["a"], {"a": sr.Source("a", Path("a"), Path("a"))}, "colmap", tmp_path, sr.Opts(), log=logs.append, tape=tape)
    line, = [x for x in logs if "size is a guess" in x]
    assert ("Add a tape-measured" in line) is not tape
