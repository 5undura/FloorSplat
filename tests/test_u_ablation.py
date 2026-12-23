"""experiments/ablation/run.py: project copies that cannot change their source, fixed held-out list, fog points."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from a_fixtures import import_experiment

ab = import_experiment(Path(__file__).resolve().parents[1] / "experiments" / "ablation", "run", as_name="ablation_run")


def make_link(target: Path, link: Path):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_copy_shares_big_files_and_isolates_the_rest(tmp_path):
    src = tmp_path / "src"
    (src / "sections/a/data/images").mkdir(parents=True)
    (src / "sections/a/data/images/f.jpg").write_bytes(b"img")
    (src / "sections/a/data_clean").mkdir()
    make_link(src / "sections/a/data/images", src / "sections/a/data_clean/images")
    (src / "merged/parts").mkdir(parents=True)
    (src / "merged/parts/a.ply").write_bytes(b"ply")
    (src / "merged/layout.json").write_text("{}")
    (src / "link").mkdir()
    (src / "link/link.json").write_text("{}")
    (src / "project.yaml").write_text("joint: {holdout_frac: 0.1}\n", encoding="utf-8")
    dst = tmp_path / "dst"
    ab.copy_project(src, dst, ["link", "merged/parts"])
    ab.edit_yaml(dst, {"joint.layout": "merge", "link.enabled": False})
    assert not (dst / "link").exists() and not (dst / "merged/parts").exists()
    assert (dst / "sections/a/data_clean/images").resolve() == (dst / "sections/a/data/images").resolve()
    assert os.path.samefile(dst / "sections/a/data/images/f.jpg", src / "sections/a/data/images/f.jpg")
    (dst / "merged/layout.json").write_text('{"changed": 1}')          # in-place write must not reach the source
    assert (src / "merged/layout.json").read_text() == "{}"
    assert yaml.safe_load((dst / "project.yaml").read_text(encoding="utf-8")) == {
        "joint": {"holdout_frac": 0.1, "layout": "merge"}, "link": {"enabled": False}}
    assert "layout" not in (src / "project.yaml").read_text(encoding="utf-8")


def test_points_follow_the_anchor_section():
    ref = np.eye(4)
    ref[:3, :3] *= 2.0
    ref[:3, 3] = [1, 2, 0]
    c, s = np.cos(0.7), np.sin(0.7)
    T = np.eye(4)
    T[:3, :3] = 1.5 * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T[:3, 3] = [-4, 3, 0]
    P, k = ab.move_points([[5, 6], [0, 1]], ref, T @ ref)
    want = (np.array([[5, 6, 0], [0, 1, 0]]) @ T[:3, :3].T + T[:3, 3])[:, :2]
    assert np.allclose(P, want) and np.isclose(k, 1.5)


def test_cli_wrapper_uses_the_fixed_held_out_list(monkeypatch):
    from floorsplat import cli
    from floorsplat.stages import joint
    monkeypatch.setattr(joint, "holdout_names", joint.holdout_names)      # restored after the test
    model = SimpleNamespace(images={1: SimpleNamespace(name="a__1.jpg"), 2: SimpleNamespace(name="a__2.jpg")})
    seen = {}

    def fake(argv):
        seen["argv"], seen["held"] = argv, joint.holdout_names(None, model, 0.5, 9)
    monkeypatch.setattr(cli, "main", fake)
    assert ab.staged_cli(["run", "x"], {"held_out": ["a__2.jpg", "b__7.jpg"], "chunks": [{"kind": "path"}]}) == 0
    assert seen == {"argv": ["run", "x"], "held": (["a__2.jpg"], [{"kind": "path"}])}


def test_failed_seed_stops_and_is_not_recorded(tmp_path, monkeypatch):
    (tmp_path / "project.yaml").write_text("joint: {}\n", encoding="utf-8")
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"held_out": []}))
    monkeypatch.setattr(ab.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    assert ab.run_seeds(tmp_path, refs, [3, 4], "joint") == 1
    assert yaml.safe_load((tmp_path / "project.yaml").read_text())["joint"]["extra_args"] == ["--seed", "3"]
    assert not list(tmp_path.glob("seeds/*/result.json"))


def test_section_psnr_uses_pinned_images_only(tmp_path):
    import cv2
    hd, ev = tmp_path / "data_holdout", tmp_path / "holdout" / "eval_30000"
    (hd / "images").mkdir(parents=True)
    ev.mkdir(parents=True)
    rename = {}
    for k, (name, err) in enumerate([("a__1.png", 0), ("a__2.png", 10), ("b__1.png", 20), ("b__2.png", 90)]):
        new = f"s{k:05d}_{name}"
        rename[new] = name
        cv2.imwrite(str(hd / "images" / new), np.full((32, 32, 3), 100, np.uint8))
        cv2.imwrite(str(ev / new), np.full((32, 32, 3), 100 + err, np.uint8))
    (hd / "split.json").write_text(json.dumps({"rename": rename}), encoding="utf-8")
    got = ab.section_psnr(SimpleNamespace(joint=tmp_path), ["a__2.png", "b__1.png"])
    assert {k: v["n"] for k, v in got.items()} == {"a": 1, "b": 1}
    assert got["a"]["psnr"] == 28.13 and got["b"]["psnr"] == 22.11


def test_refs_points_can_be_negative_and_radius_is_in_project_units(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(ab, "make_refs", lambda root, pts, anchor, unit: seen.update(pts=pts, unit=unit) or {})
    ab.main(["refs", str(tmp_path), str(tmp_path / "r.json"), "--unit", "0.5", "--points=-1.5,2;3,-4"])
    assert seen == {"pts": [[-1.5, 2.0], [3.0, -4.0]], "unit": 0.5}
