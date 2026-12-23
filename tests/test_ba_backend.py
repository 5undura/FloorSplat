"""experiments/ba_backend/run.py: Caspar against Ceres on a finished link."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from a_fixtures import import_experiment, make_model

from floorsplat.colmap import model as cm

run = import_experiment(Path(__file__).resolve().parents[1] / "experiments" / "ba_backend", "run", as_name="ba_backend_run")


def test_compares_both_backends_and_leaves_the_project_alone(tmp_path, monkeypatch):
    m = make_model(20)
    rng = np.random.default_rng(0)
    for im in m.images.values():                             # not on one line
        im.t = im.t + rng.normal(0, 1, 3)
    link = tmp_path / "p/link"
    cm.write_model(m, link / "building/sparse/0")
    (link / "db.db").write_bytes(b"db")
    cmds = []

    def call(log, *cmd):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        dst = Path(cmd[cmd.index("--output_path") + 1])
        src = Path(cmd[cmd.index("--input_path") + 1])
        x = cm.read_model(src)
        if "CASPAR" in cmd:
            x = run.shifted(x, 0.002)
        shutil.rmtree(dst)
        cm.write_model(x, dst)
        return 2.0 if "CASPAR" in cmd else 9.0
    monkeypatch.setattr(run, "call", call)
    monkeypatch.setattr(run, "reproj", lambda *a: 0.8)
    out = tmp_path / "o"
    assert run.main(["--project", str(tmp_path / "p"), "--out", str(out), "--colmap", "c", "--shift-cm", "3"]) == 0
    r = json.loads((out / "result.json").read_text())
    assert r["speedup"] == 4.5 and r["images"] == 20 and 0.05 < r["caspar_vs_ceres"]["median_cm"] < 1
    assert r["ceres"]["moved"]["max_cm"] < 1e-6
    assert [c[1] for c in cmds] == ["point_triangulator", "bundle_adjuster", "bundle_adjuster"]
    assert (link / "db.db").read_bytes() == b"db" and not (out / "db.db").exists()
    start = cm.read_images(out / "start")
    moved = [np.linalg.norm(start[k].center - im.center) for k, im in m.images.items()]
    assert np.sqrt(np.mean(np.square(moved)) / 3) == pytest.approx(0.03, rel=0.35)
