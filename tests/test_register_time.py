"""Register: seconds per step, candidate pairs without images facing away, no wide refinement rounds when nothing is off."""
import json

import numpy as np

from a_fixtures import FakeRunner, colmap_handlers, ctx_of, make_project
from floorsplat.colmap import pair_verify, runner, strata
from floorsplat.stages import register as reg
from floorsplat.stages.register import Register


def _yaw(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_times_per_step_survive_a_failed_run(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    h = colmap_handlers()
    ctx, logs = ctx_of(root)
    monkeypatch.setattr(runner, "run", FakeRunner({**h, "mapper": lambda cmd: 1}))
    assert not Register().run(ctx).ok
    monkeypatch.setattr(runner, "run", FakeRunner(h))
    assert Register().run(ctx).ok
    secs = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))["seconds"]
    assert set(secs) == {"feature_extractor", "sequential_matcher", "mapper (sparse)", "image_undistorter", reg.OTHER}
    steps = [json.loads(x)["step"] for x in (ctx.paths.colmap / reg.TIMES).read_text(encoding="utf-8").splitlines()]
    assert steps.count("mapper (sparse)") == 2 and steps.count("feature_extractor") == 1
    assert any(x.startswith("time: ") for x in logs)


def test_time_summary_adds_up_and_ignores_a_cut_line(tmp_path):
    out = tmp_path / "refine" / "it1_tri"
    for s in (3.0, 4.0):
        reg.note_time(tmp_path, ["point_triangulator", "--output_path", out], s)
    reg.note_time(tmp_path, ["image_undistorter", "--output_path", tmp_path.parent / "data"], 9.0)
    with (tmp_path / reg.TIMES).open("a") as f:
        f.write('{"step": "x"')
    assert reg.time_summary(tmp_path) == {"image_undistorter": 9.0, "point_triangulator (refine)": 7.0}
    assert reg.time_summary(tmp_path / "none") == {}


def test_nearest_pairs():
    P = np.array([[0, 0, 0], [1, 0, 5], [2, 0, 0], [30, 0, 0], [np.nan] * 3])
    assert strata.nearest_pairs(P, 0, 12.0, 300) == [(0, 1), (0, 2), (1, 2)]          # height ignored, 30 m too far
    assert strata.nearest_pairs(P, 1, 12.0, 300) == [(0, 2)]
    assert strata.nearest_pairs(P[:3], 0, 12.0, 1) == [(0, 1), (1, 2)]


def test_drop_facing_away():
    R = [_yaw(0), _yaw(80), _yaw(100), None]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2)]
    assert strata.drop_facing_away(pairs, R, 90) == [(0, 1), (0, 3), (1, 2)]          # unknown direction: kept
    assert strata.drop_facing_away([], R, 90) == []


def test_candidates_skip_images_facing_away(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    names = [f.name for f in sorted(ctx.paths.frames.glob("f_*.jpg"))]
    priors = {"frames": [{"image": n, "xyz": [0.1 * i, 0, 1.4]} for i, n in enumerate(names)]}
    yaw = {n: 180.0 if i >= 25 else 0.0 for i, n in enumerate(names)}
    ref = pair_verify.Reference({n: (_yaw(y), np.zeros(3)) for n, y in yaw.items()}, np.eye(3), np.zeros(4), {},
                                {n: int(y > 0) for n, y in yaw.items()})
    monkeypatch.setattr(reg, "FACING_MIN", 5)
    monkeypatch.setattr(pair_verify, "load_reference", lambda *a, **k: ref)
    calls, info = [], {}
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)

    def colmap(*a):
        calls.append([str(x) for x in a])
        return runner.ToolResult(0)
    Register()._spatial(ctx, colmap, priors, sorted(ctx.paths.frames.glob("f_*.jpg")), info)
    assert calls[0][0] == "matches_importer" and info["nearest"] == 45
    got = [x.split() for x in (ctx.paths.colmap / reg.SPATIAL_PAIRS).read_text(encoding="utf-8").splitlines()]
    assert len(got) == info["pairs"] == 10 and all(yaw[a] == yaw[b] for a, b in got)     # (0..3 with 21..24)
    monkeypatch.setattr(reg, "FACING_MIN", 6)                # the turned piece has 5 images: its directions are not trusted
    Register()._spatial(ctx, colmap, priors, sorted(ctx.paths.frames.glob("f_*.jpg")), {})
    assert calls[-1][0] == "spatial_matcher"
    # nothing to skip, or pass 1 unreadable: COLMAP's own command as before
    for bad in (lambda *a, **k: pair_verify.Reference({}, np.eye(3), np.zeros(4), {}), lambda *a, **k: 1 / 0):
        monkeypatch.setattr(pair_verify, "load_reference", bad)
        Register()._spatial(ctx, colmap, priors, sorted(ctx.paths.frames.glob("f_*.jpg")), {})
        assert calls[-1][0] == "spatial_matcher"


def test_skip_wide_rounds():
    s = [80.0, 40.0, 20.0, 10.0, 4.0]
    ok = {"pairs": 50, "over_10px_frac": 0.0}
    assert reg.skip_wide_rounds(s, ok, []) == [10.0, 4.0]
    assert reg.skip_wide_rounds(s, ok, [{"median_px": 7}]) == s                        # a group is off
    assert reg.skip_wide_rounds(s, {"pairs": 50, "over_10px_frac": 0.02}, []) == s
    assert reg.skip_wide_rounds(s, {"pairs": 0}, []) == s                              # nothing to judge by
    assert reg.skip_wide_rounds([80.0, 40.0], ok, []) == [40.0]
