"""colmap/gather.py: the part of a video that is not in the largest model, and register.gather_parts."""
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from a_fixtures import FakeRunner, arg, colmap_handlers, ctx_of, make_project
from floorsplat.colmap import gather, model as cm, runner
from floorsplat.stages.register import Register
from test_seam import walk

NAMES = [f"f_{i:05d}_{i * 4:06d}.jpg" for i in range(40)]
OK = {"wrong": [], "loose": []}


def part(m, a, b, shift=0.0, turn_from=None):
    """Images a..b-1 of a model in a frame of its own (twice the size, moved), the ones from turn_from on out of place."""
    ims = {}
    for i, im in m.images.items():
        if a <= i - 1 < b:
            c = 2 * im.center + shift + (0 if turn_from is None or i - 1 < turn_from else 9.0)
            ims[i] = cm.Image(i, im.q, -im.R @ c, 1, im.name, np.zeros((0, 2)), np.zeros(0, np.int64))
    return cm.Model(dict(m.cameras), ims, {})


class Colmap:
    """model_merger, bundle_adjuster and the mapper that goes on; mapper adds the images of `more`."""
    def __init__(self, full, more=None, ok=True):
        self.full, self.more, self.ok, self.calls = full, more or [], ok, []

    def __call__(self, *a):
        self.calls.append([str(x) for x in a])
        if a[0] in ("model_merger", "bundle_adjuster", "mapper"):
            have = set()
            for o in ("--input_path", "--input_path1", "--input_path2"):
                if o in a:
                    have |= {i - 1 for i in cm.read_model(arg(a, o)).images}
            m = part(self.full, 0, 40)
            keep = have | (set(self.more.pop(0)) if a[0] == "mapper" and self.more else set())
            m.images = {i: im for i, im in m.images.items() if i - 1 in keep}
            cm.write_model(m, Path(arg(a, "--output_path")))
        return runner.ToolResult(0 if self.ok else 1)

    def names(self):
        return [c[0] for c in self.calls]


@pytest.fixture
def go(tmp_path, monkeypatch):
    full, _ = walk()
    frames = tmp_path / "frames"
    frames.mkdir()
    for n in NAMES:
        (frames / n).write_bytes(b"x")
    sqlite3.connect(tmp_path / "db.db").close()

    def run(parts, colmap, seams=(), save=None):
        for k, m in enumerate(parts):
            cm.write_model(m, tmp_path / "sparse" / str(k))
        left = list(seams)
        monkeypatch.setattr(gather.seam, "check", lambda m, db: left.pop(0) if left else OK)

        def save_(numbers, folder):
            for n in numbers:
                (folder / f"f_00001_{n:06d}.jpg").write_bytes(b"x")
            return [f"f_00001_{n:06d}.jpg" for n in numbers]
        return gather.gather(tmp_path / "sparse", frames, tmp_path / "db.db", tmp_path / "work", colmap, 30.0, save or save_)
    run.full = full
    return run


def test_shared_images_join_two_models(go):
    c = Colmap(go.full)
    r = go([part(go.full, 0, 28), part(go.full, 18, 40, shift=3.0)], c)
    assert c.names() == ["model_merger", "bundle_adjuster"]
    assert (r["before"], r["after"], r["held"]) == (28, 40, []) and len(cm.read_model(r["model"]).images) == 40


def test_shared_image_out_of_place_is_not_merged(go):
    """SlugTrails PS_2 e: 1 of 13 shared images stood 7.8 m off in the smaller model and was wrong after the merge."""
    b = part(go.full, 18, 40)
    for i, move in ((19, 20.0), (20, 0.0)):              # one elsewhere and turned, one only turned
        im = b.images[i]
        new = cm.Image(i, np.array([np.cos(0.3), 0, np.sin(0.3), 0]), im.t, 1, im.name, im.xy, im.pid)
        new.t = -new.R @ (im.center + move)
        b.images[i] = new
    seen = []

    class C(Colmap):
        def __call__(self, *a):
            if a[0] == "model_merger":
                seen.append({i.name for i in cm.read_model(arg([str(x) for x in a], "--input_path2")).images.values()})
            return super().__call__(*a)
    r = go([part(go.full, 0, 28), b], C(go.full))
    assert r["after"] == 40 and r["steps"][0]["apart"] == [NAMES[18], NAMES[19]]
    assert not seen[0] & {NAMES[18], NAMES[19]} and len(seen[0]) == 20


def test_models_that_disagree_or_look_wrong_are_not_joined(go, tmp_path):
    parts = [part(go.full, 0, 28), part(go.full, 18, 40, turn_from=23)]     # half of the shared images elsewhere
    c = Colmap(go.full)
    r = go(parts, c)
    assert r["model"] is None and "model_merger" not in c.names()
    shutil.rmtree(tmp_path / "sparse")
    c = Colmap(go.full)
    r = go([parts[0], part(go.full, 18, 40)], c, [OK, OK, {"wrong": [{"before": NAMES[28]}], "loose": []}])
    assert r["model"] is None and c.names()[:2] == ["model_merger", "bundle_adjuster"] and not r["steps"][0]["used"]


def test_frames_between_bring_the_rest_back(go):
    c = Colmap(go.full, [range(22, 40)])
    r = go([part(go.full, 0, 22), part(go.full, 22, 38)], c)
    assert c.names() == ["feature_extractor", "matches_importer", "mapper"]
    assert r["after"] == 40 and r["steps"][0]["frames"] > 0
    m = c.calls[-1]
    assert m[m.index("--Mapper.abs_pose_min_num_inliers") + 1] == "15"
    assert m[m.index("--Mapper.multiple_models") + 1] == "0"            # else COLMAP goes on to models it does not write


@pytest.mark.parametrize("after", [{"wrong": [{"before": NAMES[22]}], "loose": []}, {"wrong": [], "loose": [{"before": NAMES[22]}]},
                                   {"skipped": "x"}])
def test_doubtful_result_is_not_used(go, after):
    r = go([part(go.full, 0, 22), part(go.full, 22, 38)], Colmap(go.full, [range(22, 40)]), [OK, after])
    assert r["model"] is None and r["after"] == 22 and not r["steps"][0]["used"]


def test_nothing_to_do(go, tmp_path):
    c = Colmap(go.full)
    assert go([part(go.full, 0, 35)], c)["model"] is None and not c.calls       # 5 missing
    shutil.rmtree(tmp_path / "sparse")
    r = go([part(go.full, 0, 22)], c, [{"wrong": [1], "loose": []}])
    assert "misplaced" in r["skipped"] and not c.calls


def test_a_few_images_more_are_not_worth_it(go):
    """Going on maps everything again: ADVIO 16b, third attempt, went from 56 to 210 images off for 5 more."""
    r = go([part(go.full, 0, 22)], Colmap(go.full, [range(22, 28)]))
    assert r["steps"][0]["used"] and r["model"] is None and "6 images more" in r["skipped"] and r["after"] == 22


def test_every_image_in_the_model_used_is_not_a_split(tmp_path):
    """ADVIO 13b, 303 of 303 images and a second model of 15 of them, and SlugTrails BE_2 a, 563 of 564 after the rest was
    brought back, said "covers part of the section"."""
    from test_seam import walk as w
    from floorsplat.stages.register import registered_cover
    m = w()[0]
    for k, (a, b) in enumerate(((0, 40), (0, 15))):
        cm.write_model(part(m, a, b), tmp_path / str(k))
    assert not registered_cover(tmp_path, 40, 40)["split"] and registered_cover(tmp_path, 40, 60)["split"]
    assert not registered_cover(tmp_path, 40, 41)["split"] and registered_cover(tmp_path, 40, 50)["split"]


def test_parts_brought_back_are_named_and_warned_about(go):
    """SlugTrails BE_0 b: the part came back 18% too small and no check sees it."""
    from floorsplat.stages import diagnose
    r = go([part(go.full, 0, 28), part(go.full, 18, 40, shift=3.0)], Colmap(go.full))
    assert r["runs"] == [{"from": NAMES[28], "to": NAMES[39], "images": 12}]
    assert gather.runs(NAMES, set(NAMES[5:20]), set(NAMES)) == [{"from": NAMES[20], "to": NAMES[39], "images": 20}]    # 5 images: left out
    w, = diagnose.size_warning(r["runs"], 30.0)
    assert "size" in w and f"{NAMES[28]} to {NAMES[39]} (4 to 5 s)" in w
    assert not diagnose.size_warning([], None) and NAMES[28] in diagnose.size_warning(r["runs"], None)[0]


def test_failed_command_keeps_the_model(go):
    assert go([part(go.full, 0, 22)], Colmap(go.full, ok=False))["model"] is None


def test_added_frames_sort_between_and_only_around_breaks(tmp_path):
    want = gather.wanted(NAMES, [20], 30.0)
    assert want and min(want) > 4 * 17 and max(want) < 4 * 24 and not {n % 4 for n in want} & {0}
    f = tmp_path / "f_00001_000082.jpg"
    f.write_bytes(b"x")
    new = gather.rename(f, NAMES)
    assert NAMES[20] < new < NAMES[21] and (tmp_path / new).exists()
    pairs = gather.neighbours(NAMES, [new])
    assert len(pairs) == 39 and all(new in p for p in pairs)         # 21 before (20 of them), 19 after


def test_a_single_image_far_away_is_left_out():
    m = part(walk()[0], 0, 40)
    im = m.images[25]
    m.images[25] = cm.Image(25, im.q, im.t + 20.0, 1, im.name, im.xy, im.pid)
    assert gather.strays(m, {NAMES[24], NAMES[25]}) == {NAMES[24]}
    assert gather.strays(m, {NAMES[25]}) == set()          # not one of the images brought back
    assert gather.strays(part(walk()[0], 0, 40, turn_from=20), set(NAMES)) == set()      # a step, not one image


def test_options_are_not_given_twice():
    assert gather.without(["--Mapper.abs_pose_min_num_inliers", 40, "--Mapper.x", 1], gather.LOOSE) == ["--Mapper.x", "1"]


def test_bent_models_are_left_alone(go, tmp_path, monkeypatch):
    """ADVIO 13e, third attempt: a model bent by 20 degrees agreed on 18 of the 20 shared images."""
    parts = [part(go.full, 0, 28), part(go.full, 18, 40)]
    for bad in (28, 22, 40):                 # the largest, the one to add, the two together
        shutil.rmtree(tmp_path / "sparse", ignore_errors=True)
        monkeypatch.setattr(gather, "bent", lambda m, images: len(m.images) == bad)
        c = Colmap(go.full)
        r = go(parts, c)
        assert r["model"] is None and ("skipped" in r) == (bad == 28) and ("model_merger" in c.names()) == (bad == 40)


def test_register_uses_the_larger_model(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", n_frames=40)
    (root / "v.mp4").write_bytes(b"x")
    monkeypatch.setattr(runner, "run", FakeRunner(colmap_handlers()))

    def fake(sparse, frames, db, work, colmap, fps, save, log, *a):
        work.mkdir()
        m = cm.read_model(sparse / "0")
        im = m.images[1]
        m.images[99] = cm.Image(99, im.q, im.t, 1, "extra.jpg", im.xy, im.pid)
        cm.write_model(m, work / "model")
        return {"model": work / "model", "before": 30, "after": 31, "steps": [{"used": True}], "held": []}
    monkeypatch.setattr(gather, "gather", fake)
    ctx, logs = ctx_of(root)
    assert Register().run(ctx).ok, logs
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["registered"]["images"] == 31 and info["gather"]["parts"].startswith("sparse_parts_")
    assert len(list(ctx.paths.colmap.glob("sparse_parts_*"))) == 1
    assert not (ctx.paths.colmap / "gather").exists()


def test_register_goes_on_without_it(tmp_path, monkeypatch):
    def broken(*a):
        raise ValueError("no")
    monkeypatch.setattr(gather, "gather", broken)
    for k, extra in enumerate(("", "register: {gather_parts: false}\n")):
        root = make_project(tmp_path / f"p{k}", n_frames=40, extra_yaml=extra)
        (root / "v.mp4").write_bytes(b"x")
        monkeypatch.setattr(runner, "run", FakeRunner(colmap_handlers()))
        ctx, logs = ctx_of(root)
        assert Register().run(ctx).ok
        assert any("bringing back missing images failed" in x for x in logs) == (k == 0)


def test_config():
    from floorsplat.config import ConfigError, parse
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    assert parse(base).register.gather_parts is True
    with pytest.raises(ConfigError):
        parse({**base, "register": {"gather_parts": 1}})
