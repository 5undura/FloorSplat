"""walls/noise.py: training-only opaque splats behind the walls, and experiments/noise_wall/run.py around it."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from a_fixtures import import_experiment

from floorsplat import plyio
from floorsplat.colmap import model as cm
from floorsplat.walls import noise
from floorsplat.walls.planes import WALL, Plane, plane_to_json

run = import_experiment(Path(__file__).resolve().parents[1] / "experiments" / "noise_wall", "run", as_name="noise_wall_run")


def wall(holes=()):
    """y = 0, x 0..4, z 0..2.5, room on the +y side."""
    return Plane("a:w0", WALL, "a", np.array([0, 1.0, 0]), 0.0, np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]),
                 (4.0, 2.5), list(holes))


def model(points):
    ims = {i + 1: cm.Image(i + 1, np.array([1.0, 0, 0, 0]), -np.array([x, 2.0, 1.4]), 1, f"{i}.jpg") for i, x in enumerate((1.0, 2.0, 3.0))}
    pts = {j: cm.Point3D(j, np.array(p, float), np.zeros(3), 0.5, np.array([[1, 0], [2, 0], [3, 0]])) for j, p in enumerate(points)}
    return cm.Model({}, ims, pts)


def test_noise_is_behind_the_wall_and_closed():
    P, N, rec = noise.positions([wall()], model([(x, 0.0, 1.0) for x in (0.5, 2.0, 3.5)]))
    assert rec["carved"] == 0 and len(P) == rec["placed"] > 2 * 4 * 2.5 / noise.SPACING ** 2 * 0.9
    np.testing.assert_allclose(np.unique(np.round(P[:, 1], 6)), [-0.09, -0.06])       # on the wall = nothing carved
    s = noise.splats(P, N, plyio.brush_names(2), 0)
    assert s.opacity().min() > 0.999
    R = plyio.quat_to_mat(np.stack([s.data[f"rot_{i}"] for i in range(4)], 1).astype(float))
    np.testing.assert_allclose(np.abs(R[:, 1, 2]), 1, atol=1e-5)                       # thin axis = wall normal
    # light through one layer, looking straight at it from random places away from the edges
    rng = np.random.default_rng(0)
    A = P[P[:, 1] > -0.07]
    for q in np.c_[rng.uniform(0.5, 3.5, 200), rng.uniform(0.5, 2, 200)]:
        d2 = ((A[:, [0, 2]] - q) ** 2).sum(1)
        assert np.prod(1 - 0.999 * np.exp(-d2 / (2 * noise.SIGMA ** 2))) < 0.05


def test_openings_and_seen_through_places_stay_clear():
    niche = (3.0, -0.6, 1.2)                                  # a registered point behind the plane: cameras saw past it
    P, _, rec = noise.positions([wall([(1.0, 2.0, 0.0, 2.1)])], model([niche]))
    door = (P[:, 0] > 1.0 - 0.1) & (P[:, 0] < 2.0 + 0.1) & (P[:, 2] < 2.1)
    assert not door.any() and rec["carved"] > 0
    for cx in (1.0, 2.0, 3.0):                                # no noise near any of the three sight lines
        a, b = np.array([cx, 2.0, 1.4]), np.array(niche)
        for y in (-0.06, -0.09):
            q = a + (b - a) * (y - 2.0) / (b[1] - 2.0)
            assert np.linalg.norm(P - q, axis=1).min() > noise.CARVE - 0.04
    assert len(P) > 0.6 * rec["placed"]


def test_strip_gives_back_the_scene_or_refuses():
    real = plyio.make(50, plyio.brush_names(0))
    real.data["x"] = np.arange(50)
    P, N, _ = noise.positions([wall()], model([(2, 0, 1)]))
    nz = noise.splats(P, N, real.names, 0)
    both = plyio.concat([real, nz])
    np.testing.assert_array_equal(noise.strip(both, 50, nz, 0.05).xyz, real.xyz)
    with pytest.raises(ValueError, match="pruned or added"):
        noise.strip(plyio.GaussianPly(both.data[:-1], []), 50, nz, 0.05)
    with pytest.raises(ValueError, match="reordered"):
        noise.strip(plyio.GaussianPly(both.data[::-1].copy(), []), 50, nz, 0.05)
    c0 = nz.data["f_dc_0"].copy()
    noise.recolour(nz.data, 1)
    assert (nz.data["f_dc_0"] != c0).mean() > 0.3


def test_experiment_runs_all_arms_without_touching_the_project(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    base = plyio.make(400, plyio.brush_names(0))
    base.data["x"], base.data["z"], base.data["rot_0"] = rng.uniform(0, 4, 400), rng.uniform(0, 2.5, 400), 1
    src = plyio.write(tmp_path / "src.ply", base)
    data = tmp_path / "data"
    cm.write_model(cm.Model({1: cm.Camera(1, 1, 100, 100, np.array([50.0, 50, 50, 50]))}, model([(2, 0, 1)]).images, {}), data / "sparse/0")
    planes = tmp_path / "planes.json"
    planes.write_text(json.dumps({"planes": [plane_to_json(wall())], "fit": [{"id": "a:w0", "source": "fit"}]}))
    paths = SimpleNamespace(planes_json=planes, latest_train_run=lambda *a: tmp_path)
    cfg = SimpleNamespace(train=SimpleNamespace(preset="default", trainer="brush"), tools=SimpleNamespace(brush="brush"),
                          finetune=SimpleNamespace(lr_mean=1e-6, lr_scale=1e-3))
    monkeypatch.setattr(run, "Project", lambda p: SimpleNamespace(sections=lambda: [(SimpleNamespace(name="a"), paths)], cfg=cfg))
    monkeypatch.setattr(run, "chain_flags", lambda pr, p: ())
    monkeypatch.setattr(run, "best_ply", lambda d, *a: src)
    monkeypatch.setattr(run, "section_data", lambda p: data)
    monkeypatch.setattr(run, "measure", lambda ply, *a: {"n": ply.n, "all_pct_5": 1.0, "all_pct_9": 2.0})
    seen = []

    def train(exe, data, ply, out, preset, s0, iters, fc, extra=()):
        seen.append((out.parent.name, ply.n, ply.data["f_dc_0"][-20:].copy(), list(extra)))
        out.mkdir(parents=True)
        return plyio.GaussianPly(ply.data.copy(), []), {"psnr": 20.0, "ssim": 0.8, "n_eval": 1}
    monkeypatch.setattr(run, "train", train)
    args = ["--project", "x", "--section", "a", "--out", str(tmp_path / "o"), "--rounds", "2"]
    assert run.main([*args, "--arms", "plain", "static", "noise", "patched", "--brush-noise", "b2"]) == 0
    res = json.loads((tmp_path / "o/result.json").read_text())
    assert list(res["arms"]) == ["start", "plain", "static", "noise", "patched"]
    assert all(r["vr"]["n"] == 400 for r in res["arms"].values())                 # noise is gone from every result
    by = {k: [s for s in seen if s[0] == k] for k in ("plain", "static", "noise", "patched")}
    assert {s[1] for s in by["plain"]} == {400} and by["noise"][0][1] > 400 and by["noise"][-1][1] == 400
    assert np.array_equal(by["static"][0][2], by["static"][1][2]) and not np.array_equal(by["noise"][0][2], by["noise"][1][2])
    assert by["patched"][0][3][0] == "--noise-ply" and by["patched"][0][3][-1] == str(30000 + 2 * 400)
    assert [len(by[k]) for k in ("plain", "static", "noise", "patched")] == [3, 3, 3, 1]        # rounds + polish
    n = len(seen)
    assert run.main(args) == 0 and len(seen) == n                                  # finished arms are not run again
    assert "| noise | 20.0 |" in (tmp_path / "o/result.md").read_text()
