"""Disk use: smaller stored images, database copies without descriptors, `floorsplat clean`."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from floorsplat import cli, diskclean, preflight
from floorsplat.colmap import database
from floorsplat.config import ConfigError, parse
from floorsplat.project import Project
from floorsplat.stages import base
from floorsplat.stages.extract import PickArgs, _writer
from floorsplat.stages.register import undistort_args

BASE = {"sections": [{"name": "a", "video": "a.mp4"}]}


def test_settings():
    c = parse(BASE)
    assert c.extract.max_size is None and undistort_args(c.register) == ["--jpeg_quality", "95"]
    c = parse({**BASE, "register": {"image_quality": -1, "image_max_size": 2560}})
    assert undistort_args(c.register) == ["--max_image_size", "2560"]
    for bad in ({"extract": {"max_size": 100}}, {"extract": {"max_size": True}}, {"register": {"image_max_size": 0}},
                {"register": {"image_quality": 0}}, {"register": {"image_quality": 101}}):
        with pytest.raises(ConfigError):
            parse({**BASE, **bad})


@pytest.mark.parametrize("size,want", [(None, (90, 160)), (80, (45, 80)), (400, (90, 160))])
def test_stored_frame_size(tmp_path, size, want):
    save, st = _writer(tmp_path, PickArgs(max_size=size))
    save(np.zeros((90, 160, 3), np.uint8), 7)
    assert cv2.imread(str(tmp_path / st["names"][0])).shape[:2] == want


def _db(p: Path):
    c = sqlite3.connect(p)
    c.executescript("PRAGMA user_version = 4021; CREATE TABLE images(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT);"
                    "CREATE UNIQUE INDEX nm ON images(name); CREATE TABLE keypoints(id INTEGER, data BLOB);"
                    "CREATE TABLE descriptors(id INTEGER, data BLOB);")
    c.executemany("INSERT INTO images(name) VALUES (?)", [("x",), ("y",)])
    c.execute("INSERT INTO keypoints VALUES (1, ?)", (b"k" * 24,))
    c.execute("INSERT INTO descriptors VALUES (1, ?)", (b"d" * 200000,))
    c.commit()
    c.close()


def test_copy_for_mapping(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _db(a)
    b.write_bytes(b"old content")                     # replaced, like shutil.copy2
    database.copy_for_mapping(a, b)
    c = sqlite3.connect(b)
    assert c.execute("PRAGMA user_version").fetchone()[0] == 4021
    assert c.execute("SELECT * FROM images").fetchall() == [(1, "x"), (2, "y")]
    assert c.execute("SELECT seq FROM sqlite_sequence").fetchone()[0] == 2
    assert c.execute("SELECT count(*) FROM keypoints").fetchone()[0] == 1
    assert c.execute("SELECT count(*) FROM descriptors").fetchone()[0] == 0
    assert c.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND sql NOT NULL").fetchall() == [("nm",)]
    c.close()
    assert b.stat().st_size < a.stat().st_size / 4

    (tmp_path / "no.db").write_bytes(b"not a database" * 100)      # full copy
    database.copy_for_mapping(tmp_path / "no.db", b)
    assert b.read_bytes() == (tmp_path / "no.db").read_bytes()


def _put(p: Path, n: int = 1000) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)
    return p


@pytest.fixture
def proj(tmp_path, monkeypatch):
    r = tmp_path / "p"
    _put(r / "a.mp4")
    (r / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n", encoding="utf-8")
    s = r / "sections" / "a"
    for f in ("f_00001_000000.jpg", "f_00002_000009.jpg"):
        _put(s / "frames" / f)
        _put(s / "data" / "images" / f, 500)
    (s / "frames" / "done.json").write_text('{"count": 2}', encoding="utf-8")
    _put(s / "colmap" / "db.db", 3000)
    _put(s / "colmap" / "db_verified.db", 2000)
    _put(s / "colmap" / "register.json")
    _put(s / "train" / "brush_x_failed_20260101_000000" / "log.txt", 70)
    _put(s / "train" / "brush_x_2" / "splat.ply")
    _put(r / "link" / "link.json")
    _put(r / "link" / "building" / "sparse" / "0" / "images.bin")
    _put(r / "link" / "db.db", 400)
    (r / "link" / "img").mkdir()
    os.link(s / "data" / "images" / "f_00001_000000.jpg", r / "link" / "img" / "a.jpg")
    _put(r / "merged" / "auto_place" / "b__a" / "result.json")
    _put(r / "merged" / "auto_place" / "b__a" / "db.db", 30)
    _put(r / "merged" / "auto_place" / "c__a" / "db.db", 30)               # unfinished: no result.json
    done = [("a", "extract", "done"), ("a", "register", "done"), ("a", "diagnose", "done"), ("*", "link", "done")]
    monkeypatch.setattr(cli, "status", lambda p: done)
    return r, s, done


def _files(r):
    return {p.relative_to(r).as_posix() for p in r.rglob("*") if p.is_file()}


def test_clean_lists_and_removes_only_what_is_named(proj, capsys):
    r, s, _ = proj
    before = _files(r)
    assert cli.main(["clean", str(r)]) == 0
    assert _files(r) == before and "nothing removed" in capsys.readouterr().out
    assert cli.main(["clean", str(r), "--remove", "work"]) == 0
    assert before - _files(r) == {"link/db.db", "link/img/a.jpg", "merged/auto_place/b__a/db.db"}
    assert cli.main(["clean", str(r), "--remove", "old", "inputs"]) == 0
    assert before - _files(r) == {
        "link/db.db", "link/img/a.jpg", "merged/auto_place/b__a/db.db",
        "sections/a/train/brush_x_failed_20260101_000000/log.txt", "sections/a/frames/f_00001_000000.jpg",
        "sections/a/frames/f_00002_000009.jpg", "sections/a/colmap/db.db", "sections/a/colmap/db_verified.db"}
    assert cli.main(["clean", str(r)]) == 0 and "nothing to remove" in capsys.readouterr().out


def test_clean_counts_hard_links_once(proj):
    r, _, done = proj
    it = diskclean.find(Project(r), {(a, b) for a, b, _ in done})
    assert diskclean.freed([i for i in it if i.path.name == "link"]) == 400       # the linked image frees nothing
    assert diskclean.freed([i for i in it if i.kind == "inputs"]) == 2 * 1000 + 3000 + 2000


@pytest.mark.parametrize("change", ["no_source", "not_registered", "images_are_links"])
def test_clean_keeps_inputs(proj, change):
    r, s, done = proj
    if change == "no_source":
        (r / "a.mp4").unlink()
    elif change == "not_registered":
        done.remove(("a", "register", "done"))
    else:
        f = s / "data" / "images" / "f_00001_000000.jpg"
        f.unlink()
        try:
            f.symlink_to(s / "frames" / f.name)
        except OSError:
            pytest.skip("no symlinks here")
    assert not [i for i in diskclean.find(Project(r), {(a, b) for a, b, _ in done}) if i.kind == "inputs"]


def test_clean_leaves_sources_and_named_folders(proj):
    r, s, done = proj
    old = s / "frames_prev_20260101_000000"
    _put(old / "clip.mp4")
    _put(s / "lingbot_prev_20260101_000000" / "poses.json")
    (r / "project.yaml").write_text("register: {external_poses: sections/a/lingbot_prev_20260101_000000}\n"
                                    f"sections:\n  - {{name: a, video: '{old.as_posix()}/clip.mp4'}}\n", encoding="utf-8")
    it = diskclean.find(Project(r), {(a, b) for a, b, _ in done})
    assert [t.name for i in it if i.kind == "old" for t in i.targets] == ["brush_x_failed_20260101_000000"]


def test_clean_leaves_what_is_behind_a_link(proj, tmp_path):
    r, s, done = proj
    s.rename(tmp_path / "elsewhere")
    try:
        s.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    assert {i.kind for i in diskclean.find(Project(r), {(a, b) for a, b, _ in done})} == {"work"}


def test_clean_refuses_while_running(proj, monkeypatch, capsys):
    r, _, _ = proj
    monkeypatch.setattr(base, "lock_holder", lambda p: "pid 1")
    before = _files(r)
    assert cli.main(["clean", str(r), "--remove", "work"]) == 1
    assert _files(r) == before


def test_rerun_register_without_frames_stops_before_moving(proj):
    r, s, _ = proj
    for f in s.glob("frames/*.jpg"):
        f.unlink()
    before = _files(r)
    with pytest.raises(ValueError, match="--rerun extract"):
        base.run_all(Project(r), rerun="register", echo=None)
    assert _files(r) == before


def test_estimate_counts_removed_frames(proj):
    r, s, _ = proj
    p = Project(r)
    for f in s.glob("frames/*.jpg"):
        f.unlink()
    sec, sp = p.sections()[0]
    assert preflight.section_images(sec, sp, 1100, r) == 2


def test_estimate_with_smaller_frames(proj, monkeypatch):
    r, _, _ = proj
    monkeypatch.setattr(preflight, "frame_megapixels", lambda *a: preflight.REF_MP)
    full = preflight.estimate(Project(r), [("a", "extract")]).gb
    with (r / "project.yaml").open("a", encoding="utf-8") as f:
        f.write("extract: {max_size: 1920}\n")
    assert preflight.estimate(Project(r), [("a", "extract")]).gb == pytest.approx(full / 4)
