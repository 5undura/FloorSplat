"""webexport: the web viewer folder made with SplatTransform (faked here)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from floorsplat import webexport


def fake_tool(calls, html=webexport.BOOT, fail=None):
    def run(cmd, log_file=None, **k):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        out = next(Path(c) for c in cmd if c.endswith(("level1.ply", "level2.ply", "lod-meta.json", ".voxel.json", "index.html"))
                   and not Path(c).exists())
        if fail and fail in out.name:
            return SimpleNamespace(ok=False)
        out.write_text(html if out.suffix == ".html" else json.dumps({"counts": [100, 25, 5]}))
        if out.suffix == ".html":
            (out.parent / "settings.json").write_text('{"version": 2, "cameras": []}')
            (out.parent / "index.sog").write_text("x")
        return SimpleNamespace(ok=True)
    return run


CAMS = np.array([[1.0, 2, 1.4], [1.5, 2, 1.4], [3, 2, 1.6]])


def test_writes_a_streamed_site_starting_where_filming_began(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(webexport.runner, "run", fake_tool(calls))
    ply = tmp_path / "building.ply"
    ply.write_text("ply")
    r = webexport.write(ply, tmp_path / "web", CAMS, "st", sh=False, gpu="cpu", log=lambda m: None)
    w = tmp_path / "web"
    assert "building/lod-meta.json" in (w / "index.html").read_text() and not (w / "index.sog").exists()
    cam = json.loads((w / "settings.json").read_text())["cameras"][0]["initial"]
    assert cam["position"] == [-1.0, 1.4, 2.0] and cam["target"] == [-3.0, 1.4, 2.0]       # y up, level view
    stream = calls[2]
    assert [stream[i + 1] for i, c in enumerate(stream) if c == "--tag-lod"] == ["0", "1", "2"]
    assert "--rotate=-90,0,0" in stream and "--filter-harmonics" in stream and stream[2:4] == ["-g", "cpu"]
    assert not any("collision.voxel.json" in " ".join(c) for c in calls)                    # needs a GPU
    assert "collision" not in (w / "index.html").read_text()
    assert r["counts"] == [100, 25, 5]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["building.ply", "web"]           # no temporary files left


@pytest.mark.parametrize("kw", [{"fail": "lod-meta"}, {"html": "another viewer"}])
def test_a_failure_leaves_no_half_site(tmp_path, monkeypatch, kw):
    monkeypatch.setattr(webexport.runner, "run", fake_tool([], **kw))
    (tmp_path / "b.ply").write_text("ply")
    with pytest.raises(webexport.WebExportError):
        webexport.write(tmp_path / "b.ply", tmp_path / "web", CAMS, "st", log=lambda m: None)
    assert [p.name for p in tmp_path.iterdir()] == ["b.ply"]


def test_collision_with_a_gpu(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(webexport.runner, "run", fake_tool(calls))
    (tmp_path / "b.ply").write_text("ply")
    webexport.write(tmp_path / "b.ply", tmp_path / "web", CAMS, "st", log=lambda m: None)
    assert any("--seed-pos=-1.0,1.4,2.0" in c for c in calls)
    assert '"collisionUrl": "collision.voxel.json"' in (tmp_path / "web/index.html").read_text()


def test_an_existing_folder_is_not_replaced(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web/mine.txt").write_text("x")
    with pytest.raises(webexport.WebExportError, match="already exists"):
        webexport.write(tmp_path / "b.ply", tmp_path / "web", CAMS, "st")
