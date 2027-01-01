"""extract.gpu_decode: pass 1 through several GPU readers gives the CPU's frames; anything odd goes back to the CPU.
No GPU needed: the GPU capture is a normal one here (test_real_gpu uses the PC's own decoder when it has one)."""
from __future__ import annotations

import json
import threading

import cv2
import numpy as np
import pytest

from a_fixtures import make_video
from floorsplat.colmap import runner
from floorsplat.config import ConfigError, parse
from floorsplat.stages import extract as ex


class Cap:
    """cv2.VideoCapture with one thing changed."""

    def __init__(self, video, stop_at=None, bad_at=None, change=None):
        self.c, self.i, self.stop_at, self.bad_at, self.change = ex._open(video), -1, stop_at, bad_at, change

    def grab(self):
        self.i += 1
        return self.i != self.stop_at and self.c.grab()

    def retrieve(self):
        ok, f = self.c.retrieve()
        return ok and self.i != self.bad_at, self.change(f) if self.change else f

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def get(self, p):
        return self.c.get(p)

    def release(self):
        self.c.release()


def pick(tmp_path, name, mode, monkeypatch=None, n=61, **kw):
    v = tmp_path / "v.avi"
    if not v.exists():
        make_video(v, n=n)
    if monkeypatch is not None:
        monkeypatch.setattr(ex, "_open_gpu", lambda video: Cap(video, **kw))
    logs: list[str] = []
    d = ex.pick_frames(str(v), tmp_path / name, ex.PickArgs(min_diff=1, max_frames=10, gpu_decode=mode), logs.append)
    return d, {f.name: f.read_bytes() for f in (tmp_path / name).iterdir()}, logs


def same(a, b) -> bool:
    drop = {"args", "thin"}
    return a[1] == b[1] and {k: v for k, v in a[0].items() if k not in drop} == {k: v for k, v in b[0].items() if k not in drop}


@pytest.mark.parametrize("n", [60, 61, 62])
def test_readers_give_the_same_frames_in_order(tmp_path, monkeypatch, n):
    cpu, gpu = pick(tmp_path, "cpu", "off", n=n), pick(tmp_path, "gpu", "auto", monkeypatch)
    assert same(cpu, gpu) and gpu[0]["total_frames"] == n and len(gpu[1]) == gpu[0]["count"] > 5
    assert gpu[0]["thin"]["gpu_decode"] is True and "gpu_decode" not in cpu[0]["thin"]
    assert any("(GPU decoding)" in m for m in gpu[2])


@pytest.mark.parametrize("kw, why", [
    ({"stop_at": 40}, "it read 40 frames"), ({"bad_at": 31}, "frame 31 could not be read"),
    ({"change": lambda f: np.rot90(f).copy()}, "frame size"), ({"change": lambda f: f // 2}, "its colors differ")])
def test_odd_gpu_output_goes_back_to_the_cpu(tmp_path, monkeypatch, kw, why):
    cpu, gpu = pick(tmp_path, "cpu", "off"), pick(tmp_path, "gpu", "auto", monkeypatch, **kw)
    assert same(cpu, gpu) and "gpu_decode" not in gpu[0]["thin"]
    assert any("GPU decoding not used" in m and why in m for m in gpu[2]), gpu[2]


def test_no_gpu_goes_back_to_the_cpu(tmp_path, monkeypatch):
    def no(video):
        raise ex.GpuDecodeError("no decoder")
    cpu = pick(tmp_path, "cpu", "off")
    monkeypatch.setattr(ex, "_open_gpu", no)
    gpu = pick(tmp_path, "gpu", "auto")
    assert same(cpu, gpu) and any("no decoder" in m for m in gpu[2])


def test_cancel_stops_the_readers(tmp_path, monkeypatch):
    v = tmp_path / "v.avi"
    make_video(v, n=100)
    ev, before = threading.Event(), threading.active_count()

    class Slow(Cap):
        def retrieve(self):
            if self.i > 40:
                ev.set()
            return super().retrieve()
    monkeypatch.setattr(ex, "_open_gpu", Slow)
    with runner.cancel_scope(ev), pytest.raises(runner.Cancelled):
        ex.pick_frames(str(v), tmp_path / "f", ex.PickArgs(max_frames=50, gpu_decode="auto"))
    assert threading.active_count() == before


def test_setting(tmp_path):
    base = {"sections": [{"name": "a", "video": "a.mp4"}]}
    assert parse(base).extract.gpu_decode == "off"
    assert parse({**base, "extract": {"gpu_decode": False}}).extract.gpu_decode == "off"       # YAML: bare off
    assert parse({**base, "extract": {"gpu_decode": "auto"}}).extract.gpu_decode == "auto"
    with pytest.raises(ConfigError):
        parse({**base, "extract": {"gpu_decode": "cuda"}})


def test_stage_passes_the_setting(tmp_path, monkeypatch):
    from floorsplat.project import Project
    from floorsplat.stages.base import StageContext
    v = tmp_path / "v.avi"
    make_video(v)
    (tmp_path / "project.yaml").write_text(
        f"sections:\n  - {{name: s1, video: '{v.as_posix()}'}}\nextract: {{gpu_decode: auto}}\n", encoding="utf-8")
    monkeypatch.setattr(ex, "_open_gpu", lambda video: Cap(video))
    p = Project(tmp_path)
    sec, paths = p.sections()[0]
    assert ex.Extract().run(StageContext(p, sec, paths, lambda m: None)).ok
    d = json.loads(paths.frames_done.read_text(encoding="utf-8"))
    assert d["args"]["gpu_decode"] == "auto" and d["thin"]["gpu_decode"] is True


def test_real_gpu(tmp_path):
    """Whatever this PC decodes this small file with, the stage finishes and says what it used."""
    d, files, logs = pick(tmp_path, "gpu", "auto")
    assert d["count"] == len(files) > 5 and any("GPU decoding" in m for m in logs)
