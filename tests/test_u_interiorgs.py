"""experiments/interiorgs: compressed PLY reading, route planning, rendering, scoring against the true route."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from a_fixtures import import_experiment

from floorsplat import plyio
from floorsplat.colmap import model as cm

_IG = Path(__file__).resolve().parents[1] / "experiments" / "interiorgs"
_ST = Path(__file__).resolve().parents[1] / "experiments" / "seethrough"   # splat_render
try:
    sgply = import_experiment(_IG, "sgply")
    walk = import_experiment(_IG, "walk", also=["splat_render"], path=[_ST])
except ImportError as e:
    pytest.skip(f"experiments/interiorgs not importable: {e}", allow_module_level=True)


def two_rooms(dens=40, seed=0) -> plyio.GaussianPly:
    """6 x 5 m and 5 x 5 m rooms, 2.6 m high, a 1 m door in the wall at x = 6."""
    rng = np.random.default_rng(seed)
    P = []

    def rect(o, u, v, n):
        P.append(np.asarray(o, float) + rng.random((n, 1)) * np.asarray(u, float) + rng.random((n, 1)) * np.asarray(v, float))
    rect([0, 0, 0], [11, 0, 0], [0, 5, 0], 11 * 5 * dens * 4)
    rect([0, 0, 2.6], [11, 0, 0], [0, 5, 0], 11 * 5 * dens)
    up = [0, 0, 2.6]
    for o, u in (([0, 0, 0], [11, 0, 0]), ([0, 5, 0], [11, 0, 0]), ([0, 0, 0], [0, 5, 0]), ([11, 0, 0], [0, 5, 0]),
                 ([6, 0, 0], [0, 2, 0]), ([6, 3, 0], [0, 2, 0])):
        rect(o, u, up, int(np.linalg.norm(u) * 2.6 * dens * 4))
    xyz = np.concatenate(P)
    ply = plyio.make(len(xyz), plyio.brush_names(0))
    d = ply.data
    d["x"], d["y"], d["z"] = xyz.T
    c = 0.5 + 0.4 * np.sin(xyz @ rng.normal(0, 3, (3, 3)))
    for i in range(3):
        d[f"f_dc_{i}"] = (c[:, i] - 0.5) / sgply.SH_C0
    d["opacity"] = 3.0
    d["rot_0"] = 1.0
    for i in range(3):
        d[f"scale_{i}"] = np.log(0.03)
    return ply


def test_compressed_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    p = plyio.make(700, plyio.brush_names(0))
    q = rng.normal(size=(700, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(4):
        p.data[f"rot_{i}"] = q[:, i]
    for i, ax in enumerate("xyz"):
        p.data[ax] = rng.uniform(-5, 5, 700)
        p.data[f"scale_{i}"] = rng.uniform(-6, -2, 700)
        p.data[f"f_dc_{i}"] = rng.uniform(-1.5, 1.5, 700)
    p.data["opacity"] = rng.uniform(-3, 3, 700)
    f = sgply.compress(p, tmp_path / "c.ply")
    assert sgply.is_compressed(f)
    r = sgply.load(f)
    assert r.n == 700 and np.abs(r.xyz - p.xyz).max() < 0.01
    q2 = np.stack([r.data[f"rot_{i}"] for i in range(4)], 1)
    assert np.abs(np.abs((q * q2).sum(1)) - 1).max() < 1e-4                # same rotation (sign free)
    assert np.abs(r.data["scale_0"] - p.data["scale_0"]).max() < 0.01
    assert np.abs(r.opacity() - p.opacity()).max() < 0.005
    plain = plyio.write(tmp_path / "p.ply", p)
    assert not sgply.is_compressed(plain) and sgply.load(plain).n == 700


def _plan(tmp_path, sections=3):
    scene = tmp_path / "scene"
    scene.mkdir()
    sgply.compress(two_rooms(), scene / "3dgs_compressed.ply")
    out = tmp_path / "out"
    assert walk.main(["plan", "--scene", str(scene), "--out", str(out), "--sections", str(sections)]) == 0
    return out, json.loads((out / "walk.json").read_text(encoding="utf-8"))


def test_plan_walks_both_rooms_in_overlapping_captures(tmp_path):
    out, w = _plan(tmp_path)
    C = np.array([f["C"] for f in w["frames"]])
    assert abs(w["floor_z"]) < 0.06 and np.allclose(C[:, 2], w["floor_z"] + 1.4, atol=0.05)
    assert C[:, 0].min() < 5 and C[:, 0].max() > 7                         # went through the door
    assert (C[:, 0].min() > 0.3) and C[:, 0].max() < 10.7 and C[:, 1].min() > 0.3 and C[:, 1].max() < 4.7
    door = (C[:, 0] > 5.8) & (C[:, 0] < 6.2)
    assert np.all(np.abs(C[door, 1] - 2.5) < 0.4)                          # crossed the wall only at the door
    s = w["sections"]
    assert s[0]["first"] == 0 and s[-1]["last"] == len(C) - 1
    assert all(a["last"] > b["first"] for a, b in itertools.pairwise(s))     # each capture overlaps the next
    R = np.array(w["frames"][0]["R"])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.linalg.det(R) > 0
    assert (out / "route.png").exists()


def _occupancy(scene: Path, x1: float, y1: float = 4.8, H: int = 120):
    """InteriorGS-style occupancy.png/json: free (255) only for 0.2 < x < x1, 0.2 < y < y1; columns run along -x."""
    import cv2
    lo, s, W = (-0.5, -0.5), 0.05, 240
    x = lo[0] + (W - 1 - np.arange(W) + 0.5) * s
    y = lo[1] + (np.arange(H) + 0.5) * s
    im = np.where(((y > 0.2) & (y < y1))[:, None] & ((x > 0.2) & (x < x1))[None, :], 255, 0).astype(np.uint8)
    cv2.imwrite(str(scene / "occupancy.png"), im)
    (scene / "occupancy.json").write_text(json.dumps({"scale": s, "min": [lo[0], lo[1], 0.1],
                                                      "max": [lo[0] + W * s, lo[1] + H * s, 1.0]}), encoding="utf-8")


def test_plan_uses_scene_occupancy(tmp_path):
    """Free space from the scene's occupancy map when it has one (InteriorGS floors: too few splat centres)."""
    out, w = _plan(tmp_path)
    assert w["free_source"] == "splats"
    _occupancy(tmp_path / "scene", 5.8)                                    # left room only
    assert walk.main(["plan", "--scene", str(tmp_path / "scene"), "--out", str(out)]) == 0
    w = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    C = np.array([f["C"] for f in w["frames"]])
    assert w["free_source"] == "occupancy" and C[:, 0].max() < 5.8 and C[:, 0].min() > 0.2
    assert 10 < w["walkable_m2"] < 5.6 * 4.6                               # the left room, minus the clearance
    assert walk.main(["plan", "--scene", str(tmp_path / "scene"), "--out", str(out), "--free", "splats"]) == 0
    w = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    assert w["free_source"] == "splats" and max(f["C"][0] for f in w["frames"]) > 7   # through the door again
    (tmp_path / "scene" / "occupancy.png").unlink()
    with pytest.raises(FileNotFoundError):
        walk.main(["plan", "--scene", str(tmp_path / "scene"), "--out", str(out), "--free", "occupancy"])


def test_plan_keeps_off_occupancy_free_space_without_splats(tmp_path):
    """Free in occupancy.png but no splats there (InteriorGS 0002_839955: a quarter of its free space): the route stays
    where the splats are, so no frame renders as blank background."""
    ply = two_rooms()
    far = ply.data[:20].copy()                                              # a few stray splats 5 m past the far wall
    far["x"], far["y"], far["z"] = 3.0, 10.0, 1.0                           # stretch the grid like 0002's outliers
    ply.data = np.concatenate([ply.data, far])
    scene, out = tmp_path / "scene", tmp_path / "out"
    scene.mkdir()
    sgply.compress(ply, scene / "3dgs_compressed.ply")
    _occupancy(scene, 5.8, y1=9.0, H=220)                                   # free 4 m past the room's far wall (y = 5)
    assert walk.main(["plan", "--scene", str(tmp_path / "scene"), "--out", str(out)]) == 0
    w = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    C = np.array([f["C"] for f in w["frames"]])
    assert w["free_source"] == "occupancy" and C[:, 1].max() < 5.5
    assert w["free_without_splats_m2"] > 5.6 * 3                            # most of the band past the wall


def test_plan_stays_inside_the_rooms_of_structure_json(tmp_path):
    """occupancy.png is free outside the building too (InteriorGS 0002_839955): with room outlines the walk stays inside,
    and still goes from room to room through the door."""
    out, _ = _plan(tmp_path)
    scene = tmp_path / "scene"
    _occupancy(scene, 5.8)
    import cv2
    cv2.imwrite(str(scene / "occupancy.png"), np.full((120, 240), 255, np.uint8))     # everything free, outside included
    left, right = [[0, 0], [5.9, 0], [5.9, 5], [0, 5]], [[6.1, 0], [11, 0], [11, 5], [6.1, 5]]
    door = {"type": "DOOR", "thickness": 0.2, "profile": [[6, 2, 2.2], [6, 3, 2.2], [6, 3, 0], [6, 2, 0]]}

    def plan(rooms, holes):
        (scene / "structure.json").write_text(json.dumps({"rooms": [{"profile": r} for r in rooms], "holes": holes}),
                                              encoding="utf-8")
        assert walk.main(["plan", "--scene", str(scene), "--out", str(out)]) == 0
        w = json.loads((out / "walk.json").read_text(encoding="utf-8"))
        assert w["free_source"] == "occupancy+rooms"
        return np.array([f["C"] for f in w["frames"]])
    C = plan([left, right], [door])
    assert C[:, 0].min() > 0.2 and C[:, 0].max() < 10.8 and C[:, 1].min() > 0.2 and C[:, 1].max() < 4.8
    assert C[:, 0].min() < 5 and C[:, 0].max() > 7
    at = (C[:, 0] > 5.9) & (C[:, 0] < 6.1)
    assert at.any() and np.all(np.abs(C[at, 1] - 2.5) < 0.4)
    C = plan([left, right], [{**door, "type": "WINDOW"}])                   # no door: stays in the larger room
    assert C[:, 0].max() < 5.8


def test_render_frames_and_init_project(tmp_path):
    out, w = _plan(tmp_path, sections=2)
    assert walk.main(["render", "--out", str(out), "--size", "64x36", "--every", "40", "--workers", "1"]) == 0
    import cv2
    shots = sorted((out / "all").glob("*.jpg"))
    assert len(shots) == len(w["frames"][::40])
    img = cv2.imread(str(shots[0]))
    assert img.shape == (36, 64, 3) and img.std() > 5                       # not an empty frame
    s1 = sorted(p.name for p in (out / "photos" / "s1").glob("*.jpg"))
    assert s1 and all(w["sections"][0]["first"] <= int(n[:5]) <= w["sections"][0]["last"] for n in s1)
    from floorsplat import config
    proj = tmp_path / "proj"
    assert walk.main(["init", "--out", str(out), "--project", str(proj)]) == 0
    cfg = config.load(proj / "project.yaml")
    assert [s.name for s in cfg.sections] == ["s1", "s2"] and cfg.sections[0].images.endswith("photos/s1")


def _fake_project(tmp_path, w, shift_s2=(0.0, 0.0, 0.0), scale=1.0):
    """FloorSplat project after merge: section models in their own frame, layout.json putting them into a building frame
    that is the true scene turned 30 deg, moved, and scaled by `scale`; s2 is off by shift_s2 (m)."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n" + "".join(
        f"  - {{name: {s['name']}, images: p/{s['name']}}}\n" for s in w["sections"]), encoding="utf-8")
    a = np.radians(30)
    Rb = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    B = np.eye(4)
    B[:3, :3], B[:3, 3] = scale * Rb, [3, -2, 0.5]                          # true -> building
    lay = {}
    for k, s in enumerate(w["sections"]):
        L = np.eye(4)                                                    # section model -> true scene (arbitrary)
        L[:3, :3] = 0.5 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        L[:3, 3] = [k, 2 * k, 0]
        M = B @ L
        if s["name"] == "s2":
            M[:3, 3] += np.asarray(shift_s2) * scale
        frames = range(s["first"], s["last"] + 1)
        sec = root / "sections" / s["name"]
        (sec / "frames").mkdir(parents=True)
        (sec / "frames" / "done.json").write_text(json.dumps({"names": [f"{i:05d}.jpg" for i in frames]}))
        Li = np.linalg.inv(L)
        images = {}
        for j, i in enumerate(frames):
            C = Li[:3, :3] @ np.array(w["frames"][i]["C"]) + Li[:3, 3]
            Rw = np.array(w["frames"][i]["R"]) @ (L[:3, :3] / 0.5)           # world-to-camera in model frame
            images[j + 1] = cm.Image(j + 1, plyio.mat_to_quat(Rw[None])[0], -Rw @ C, 1, f"f_{j + 1:05d}_{j:06d}.jpg")
        cm.write_model(cm.Model({1: cm.Camera(1, 1, 64, 36, np.array([40.0, 40, 32, 18]))}, images, {}),
                       sec / "data" / "sparse" / "0")
        lay[s["name"]] = {"matrix_4x4": M.tolist(), "source": "auto"}
    (root / "merged").mkdir()
    (root / "merged" / "layout.json").write_text(json.dumps({"version": 1, "sections": lay}))
    return root


def test_score_finds_scale_and_section_offset(tmp_path):
    out, w = _plan(tmp_path, sections=2)
    root = _fake_project(tmp_path, w, scale=1.1)
    res = walk.score(walk.collect(root, w), w)
    assert res["frames_registered"] == sum(s["last"] - s["first"] + 1 for s in w["sections"])
    assert res["building"]["scale_error_pct"] == pytest.approx(10.0, abs=0.1)
    assert res["building"]["tilt_deg"] < 0.1 and res["building"]["median_error_m"] < 0.01
    assert all(r["offset_m"] < 0.01 and r["yaw_deg"] < 0.1 for r in res["sections"].values())

    root.rename(tmp_path / "proj_ok")
    root = _fake_project(tmp_path, w, shift_s2=(1.0, 0, 0))
    res = walk.score(walk.collect(root, w), w)
    s1, s2 = res["sections"]["s1"], res["sections"]["s2"]
    ref, other = (s1, s2) if res["reference"] == "s1" else (s2, s1)
    assert ref["offset_m"] < 0.01 and other["offset_m"] == pytest.approx(1.0, abs=0.01)   # the 1 m slip
    assert s2["own_fit_median_m"] < 0.01 and abs(s2["scale_ratio"] - 1) < 0.01
    assert walk.main(["score", "--out", str(out), "--project", str(root)]) == 0
    assert json.loads((out / "score.json").read_text())["sections"]["s2"]["registered"].count("/") == 1


def test_geometry_metric():
    rng = np.random.default_rng(0)
    gt = np.c_[rng.uniform(0, 4, 20000), rng.uniform(0, 4, 20000), rng.uniform(0, 2.5, 20000)]
    route = np.array([[2.0, 2.0, 1.4]])
    same = walk.geometry(gt + rng.normal(0, 0.005, gt.shape), gt, route)
    assert same["f1"] > 0.99 and same["chamfer_l1_m"] < 0.02
    off = walk.geometry(gt + [0.1, 0, 0], gt, route)                     # everything 10 cm off
    assert off["f1"] < 0.3 and off["accuracy_m"] > 0.05
    half = walk.geometry(gt[gt[:, 0] < 2], gt, route)                     # half the scene missing
    assert half["precision"] > 0.99 and half["recall"] < 0.6
    far = np.vstack([gt, gt + [30.0, 0, 0]])                               # far away parts are not scored
    assert walk.geometry(far, gt, route)["pred_points"] == same["pred_points"]


def test_score_geometry_with_final_ply(tmp_path):
    out, w = _plan(tmp_path, sections=2)
    root = _fake_project(tmp_path, w)
    fit = walk.score(walk.collect(root, w), w)["fit"]
    gt = sgply.load(w["scene"])                                            # final PLY = the scene in building coords
    B = np.linalg.inv(np.c_[np.r_[fit["s"] * np.array(fit["R"]), [[0, 0, 0]]], np.r_[fit["t"], 1]])
    ply = plyio.make(gt.n, plyio.brush_names(0))
    for k in ply.names:
        ply.data[k] = gt.data[k]
    xyz = gt.xyz @ B[:3, :3].T + B[:3, 3]
    ply.data["x"], ply.data["y"], ply.data["z"] = xyz.T
    plyio.write(tmp_path / "final.ply", ply)
    assert walk.main(["score", "--out", str(out), "--project", str(root), "--ply", str(tmp_path / "final.ply")]) == 0
    g = json.loads((out / "score.json").read_text())["geometry"]
    assert g["f1"] > 0.99 and g["chamfer_l1_m"] < 0.01


def _link_model(root: Path) -> None:
    """link/building/sparse/0 from the fake project: each section's images moved by its layout.json matrix and
    named <section>__<name>, as the link stage writes them."""
    lay = json.loads((root / "merged" / "layout.json").read_text())["sections"]
    images, k = {}, 0
    for n, e in lay.items():
        M = np.array(e["matrix_4x4"], float)
        s = np.cbrt(np.linalg.det(M[:3, :3]))
        R = M[:3, :3] / s
        m = cm.read_model(root / "sections" / n / "data" / "sparse" / "0")
        for im in m.images.values():
            k += 1
            Cb = M[:3, :3] @ im.center + M[:3, 3]
            Rw = im.R @ R.T
            images[k] = cm.Image(k, plyio.mat_to_quat(Rw[None])[0], -Rw @ Cb, 1, f"{n}__{im.name}")
    cm.write_model(cm.Model({1: cm.Camera(1, 1, 64, 36, np.array([40.0, 40, 32, 18]))}, images, {}),
                   root / "link" / "building" / "sparse" / "0")


def test_score_link_model_matches_merge_layout(tmp_path):
    out, w = _plan(tmp_path, sections=2)
    root = _fake_project(tmp_path, w, scale=1.1, shift_s2=(0.5, 0, 0))
    assert walk.collect_link(root, w) == {}                              # no link model yet
    _link_model(root)
    a = walk.score(walk.collect(root, w), w)
    b = walk.score(walk.collect_link(root, w), w)
    assert b["frames_registered"] == a["frames_registered"]
    assert b["building"] == a["building"]
    for n in a["sections"]:
        assert b["sections"][n]["offset_m"] == pytest.approx(a["sections"][n]["offset_m"], abs=1e-3)
    assert walk.main(["score", "--out", str(out), "--project", str(root), "--stage", "link", "--no-geometry"]) == 0
    assert json.loads((out / "score_link.json").read_text())["stage"] == "link"
    assert not (out / "score.json").exists()                              # merge score left alone


def test_batch_eval_runs_resumes_and_tabulates(tmp_path):
    be = import_experiment(_IG, "batch_eval")
    calls = []

    def fake_score(a):
        res = {"frames_total": 10, "frames_registered": 9, "reference": "s1",
               "building": {"scale_error_pct": 1.5, "tilt_deg": 0.2, "median_error_m": 0.03},
               "sections": {"s1": {"offset_m": 0.0, "yaw_deg": 0.0, "scale_ratio": 1.0},
                            "s2": {"offset_m": 0.4, "yaw_deg": 2.0, "scale_ratio": 0.97}}}
        name = "score.json" if a.stage == "merge" else "score_link.json"
        (Path(a.out) / name).write_text(json.dumps(res))
        return 0

    class FakeWalk:
        @staticmethod
        def cmd_plan(a):
            calls.append("plan")
            (Path(a.out) / "walk.json").write_text(json.dumps({"sections": []}))
            return 0

        @staticmethod
        def cmd_render(a):
            calls.append("render")
            w = json.loads((Path(a.out) / "walk.json").read_text())
            (Path(a.out) / "walk.json").write_text(json.dumps(w | {"render": {}}))
            (Path(a.out) / "photos").mkdir()
            return 0

        @staticmethod
        def cmd_init(a):
            calls.append("init")
            Path(a.project).mkdir()
            (Path(a.project) / "project.yaml").write_text("sections: []\n")
            return 0

        cmd_score = staticmethod(fake_score)

    def fake_run(proj, until):
        calls.append(f"run {until}")
        (proj / "link").mkdir(exist_ok=True)
        (proj / "link" / "link.json").write_text(json.dumps({"warnings": ["weak contact"]}))
        return 0

    args = be.main.__globals__["argparse"].Namespace(
        until="link", sections=2, overlap=0.3, step=0.15, cam_height=1.4, seed=0, size="64x36", hfov=75.0,
        workers=1, no_geometry=True, clear=0.4, cover=2.0)
    st = be.run_scene(tmp_path / "sceneA", tmp_path / "work", args, walk=FakeWalk, run=fake_run)
    assert st["ok"] and calls == ["plan", "render", "init", "run link"]
    calls.clear()
    st = be.run_scene(tmp_path / "sceneA", tmp_path / "work", args, walk=FakeWalk, run=fake_run)
    assert calls == ["run link"]                                          # resumed: only floorsplat runs again
    assert st["steps"]["plan"] == "kept"

    def failing_run(proj, until):
        return 3
    st = be.run_scene(tmp_path / "sceneB.ply", tmp_path / "work", args, walk=FakeWalk, run=failing_run)
    assert not st["ok"] and st["steps"]["floorsplat"] == "failed"

    assert be.main(["table", "--work", str(tmp_path / "work")]) == 0
    rows = list(__import__("csv").DictReader(open(tmp_path / "work" / "summary.csv", encoding="utf-8")))
    a_rows = [r for r in rows if r["scene"] == "sceneA"]
    assert [r["stage"] for r in a_rows] == ["merge", "link"]
    link_row = a_rows[1]
    assert link_row["max_offset_m"] == "0.4" and link_row["max_yaw_deg"] == "2.0"
    assert link_row["max_scale_dev_pct"] == "3.0" and link_row["link_warnings"] == "1"
    assert a_rows[0]["link_warnings"] == ""
    b_row = next(r for r in rows if r["scene"] == "sceneB")
    assert b_row["status"] == "floorsplat" and b_row["stage"] == ""
    assert "| sceneA | link |" in (tmp_path / "work" / "summary.md").read_text(encoding="utf-8")


def test_nav_map_scored_against_occupancy(tmp_path, monkeypatch, capsys):
    """The project's building is the scene turned by 30 degrees, moved and 2% too large; with door and both rooms."""
    from floorsplat import navmap
    from floorsplat.project import Project
    scene, out, proj = tmp_path / "scene", tmp_path / "out", tmp_path / "p"
    scene.mkdir()
    out.mkdir()
    proj.mkdir()
    ply = two_rooms()
    plyio.write(scene / "scene.ply", ply)
    _occupancy(scene, 10.8)
    cv2 = walk.cv2
    im = cv2.imread(str(scene / "occupancy.png"), cv2.IMREAD_GRAYSCALE)
    X, Y = np.meshgrid(-0.5 + (im.shape[1] - 0.5 - np.arange(im.shape[1])) * 0.05, -0.5 + (np.arange(im.shape[0]) + 0.5) * 0.05)
    wall = (np.abs(X - 6) < 0.05) & (np.abs(Y - 2.5) > 0.5)
    cv2.imwrite(str(scene / "occupancy.png"), np.uint8((X > 0.05) & (X < 10.95) & (Y > 0.05) & (Y < 4.95) & ~wall) * 255)
    x = np.arange(1.0, 10.0, 0.1)
    C = np.c_[x, np.full(len(x), 2.5), np.full(len(x), 1.4)]
    (out / "walk.json").write_text(json.dumps({"scene": str(scene / "scene.ply"), "frames": [
        {"i": i, "C": c.tolist()} for i, c in enumerate(C)], "sections": [{"name": "s1", "first": 0, "last": len(C) - 1}]}))
    (proj / "project.yaml").write_text("sections:\n  - {name: s1, video: a.mp4}\n")
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    M = np.eye(4)
    M[:3, :3] = 1.02 * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M[:3, 3] = [3, -7, 0.5]
    plyio.write(Project(proj).building_ply, plyio.transform(ply, M))
    B = C @ M[:3, :3].T + M[:3, 3]
    monkeypatch.setattr(walk, "collect", lambda *a: {"s1": (B, C)})
    monkeypatch.setattr(navmap, "project_cameras", lambda pr: B)
    assert walk.main(["nav", "--out", str(out), "--project", str(proj)]) == 0
    r = json.loads((out / "score_nav.json").read_text())
    for n in ("building", "scene_splats"):
        for k in ("free_precision", "free_recall", "obstacle_precision", "obstacle_recall"):
            assert r[n][k] > 0.95, (n, k, r[n])
    assert (out / "nav" / "nav_map.yaml").exists()
    # a building placed 1 m off scores clearly worse
    monkeypatch.setattr(walk, "collect", lambda *a: {"s1": (B + [0, 1.0, 0], C)})
    walk.main(["nav", "--out", str(out), "--project", str(proj)])
    assert json.loads((out / "score_nav.json").read_text())["building"]["obstacle_precision"] < 0.5
