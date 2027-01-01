"""LingBot-Map 2.0 for portrait images and small GPUs: square input, low memory mode, chunks (lingbot_run.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from floorsplat import lingbot as lb
from floorsplat import lingbot_run as lr
from floorsplat.colmap import external_poses as xp
from floorsplat.config import ConfigError, parse
from floorsplat.stages.poses import DONE, Poses, out_dir, settings
from test_v_lingbot import calls, setup

# stands in for the clone's lingbot_map2: infer.py reads what lingbot_run.py patched and writes it down
FAKE_STREAM = '''
class GCRStream:
    def create_stream(self, *, output_device="cpu", offload_kv=False):
        return ("stream", offload_kv)
'''
FAKE_CLI = '''
def load_model(path, *, backbone_bf16=False):
    return backbone_bf16
'''
ASK = '''
import os
if os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lingbot_map2", "utils")):
    from lingbot_map2.models import gcr_stream
    from lingbot_map2.utils import cli
    s = gcr_stream.GCRStream().create_stream()
    print("PATCHED", cli.load_model("x"), s if isinstance(s, tuple) else (type(s).__name__, s.length, s.overlap))
'''


def fake_package(repo: Path) -> None:
    for d, name, text in (("models", "gcr_stream", FAKE_STREAM), ("utils", "cli", FAKE_CLI)):
        (repo / "lingbot_map2" / d).mkdir(parents=True)
        (repo / "lingbot_map2" / d / f"{name}.py").write_text(text, encoding="utf-8")
    f = repo / "infer.py"
    t = f.read_text(encoding="utf-8").replace('ap.add_argument("--no-depth"',
                                              'ap.add_argument("--width"); ap.add_argument("--height")\n'
                                              'ap.add_argument("--no-depth"')
    f.write_text(t + ASK, encoding="utf-8")


def portrait(ctx, w=72, h=128) -> None:
    for f in ctx.paths.frames.glob("f_*.jpg"):
        cv2.imencode(".jpg", np.full((h, w, 3), 90, np.uint8))[1].tofile(str(f))


def lb_log(ctx) -> str:
    return (ctx.project.logs / "s1_poses_lingbot.log").read_text(encoding="utf-8")


def test_landscape_on_a_big_gpu_is_unchanged(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    portrait(ctx, 128, 72)
    assert Poses().run(ctx).ok
    argv = calls(log)[0]["argv"]
    assert "--width" not in argv and not any("lingbot_run" in m or "low GPU memory" in m for m in logs)
    assert not {"input_wh", "chunk"} & set(json.loads((out_dir(ctx.paths) / DONE).read_text(encoding="utf-8"))["settings"])


def test_portrait_gets_a_square_input(tmp_path, monkeypatch):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch)
    fake_package(fk["repo"])
    portrait(ctx)
    assert Poses().run(ctx).ok, logs
    argv = calls(log)[0]["argv"]
    assert argv[argv.index("--width") + 1] == "384" and argv[argv.index("--height") + 1] == "384"
    assert settings(ctx)["input_wh"] == [384, 384] and Poses().is_done(ctx)
    assert not any("settings changed" in m for m in logs)
    rc = ctx.project.cfg.register
    rc.lingbot_portrait_wh = [448, 448]                      # another size: says so, does not redo by itself
    assert Poses().is_done(ctx) and any("settings changed" in m for m in logs)
    rc.lingbot_args = ["--width=512", "--height", 288]       # the user's own size wins
    assert "input_wh" not in settings(ctx)
    rc.lingbot_args, rc.lingbot_portrait_wh = [], []
    assert "input_wh" not in settings(ctx)


@pytest.mark.parametrize("vram, reg, low, chunk", [
    ("8", "", True, False), ("24", "", False, False), ("8", ", lingbot_low_memory: false", False, False),
    ("24", ", lingbot_chunk: [150, 30]", False, True), ("24", ", lingbot_low_memory: true, lingbot_chunk: [150, 30]", True, True)])
def test_low_memory_and_chunks_go_through_the_wrapper(tmp_path, monkeypatch, vram, reg, low, chunk):
    root, ctx, logs, log, fk = setup(tmp_path, monkeypatch, extra_reg=reg)
    monkeypatch.setenv("FLOORSPLAT_VRAM_GB", vram)
    fake_package(fk["repo"])
    r = Poses().run(ctx)
    assert r.ok, (r.message, logs)
    c = calls(log)[0]                                        # infer.py sees only its own options
    assert c["argv"][0] == "--checkpoint" and "--chunk" not in c["argv"]
    assert "--no-compile" in c["argv"] or not low
    want = f"PATCHED {low} " + ("('ChunkStream', 150, 30)" if chunk else f"('stream', {low})")
    assert want in lb_log(ctx)
    assert settings(ctx).get("chunk") == ([150, 30] if chunk else None)


def test_wrapped_command_and_unknown_gpu(monkeypatch):
    from floorsplat import gpu
    assert lb.wrapped(["py", "infer.py", "--x"], False) == ["py", "infer.py", "--x"]
    c = lb.wrapped(["py", "infer.py", "--x"], True, [150, 30])
    assert Path(c[1]).is_file() and c[2:] == ["--low-memory", "--chunk", "150,30", "infer.py", "--x"]
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: None)
    assert lb.low_memory(None) is False and lb.low_memory(True) is True
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: 16)
    assert lb.low_memory(None) is False


def walk(n: int) -> np.ndarray:
    P = np.tile(np.eye(4), (n, 1, 1))
    a = 0.05 * np.arange(n)
    P[:, 0, 0] = P[:, 2, 2] = np.cos(a)
    P[:, 0, 2], P[:, 2, 0] = np.sin(a), -np.sin(a)
    P[:, :3, 3] = np.c_[np.cumsum(np.cos(a)), 0.1 * np.sin(3 * a), np.cumsum(np.sin(a))] * 0.1
    return P


def test_chunks_are_joined_into_one_path():
    """Every stream reports the same walk in its own size, turn and origin, first 8 poses together like LingBot."""
    gt, made = walk(70), []

    class One:
        def __init__(self):
            k = len(made)
            made.append(self)
            R, _ = cv2.Rodrigues(np.array([0.1, 0.5, -0.2]) * k)
            self.T, self.seen, self.closed = (1.0 + 0.4 * k, R, np.array([3.0, -1.0, 2.0]) * k), [], False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

        def online(self, i, persistent=True):
            assert persistent
            self.seen.append(i)
            if len(self.seen) < 8:
                return None
            now = self.seen if len(self.seen) == 8 else [i]
            return {"poses_c2w": lr.moved(gt[now], self.T), "depth": np.full((len(now), 2, 2, 1), self.T[0]), "pose_enc": 1}

    out, depth = [], []
    with lr.ChunkStream(One, 30, 12) as s:
        for i in range(len(gt)):
            p = s.online(i, persistent=False)
            if p is not None:
                assert "pose_enc" not in p
                out += list(p["poses_c2w"])
                depth += list(p["depth"][:, 0, 0, 0])
    assert len(made) == 4 and all(m.closed for m in made) and made[1].seen[:12] == list(range(18, 30))
    assert np.allclose(np.array(out), gt, atol=1e-5) and np.allclose(depth, 1.0, atol=1e-5)


def test_crop_notes():
    def note(wh):
        k = xp.crop_kept((2160, 3840), wh)
        return xp.crop_note(xp.ExternalPoses("lingbot", [], {}, info={"crop_kept": k, "input_wh": list(wh),
                                                                     "image_wh": [2160, 3840]}))
    assert note((512, 288)).startswith("warning: LingBot saw only 32%") and "lingbot_portrait_wh" in note((512, 288))
    assert note((384, 384)).startswith("note: LingBot saw 56%")


def test_settings_are_checked():
    base = {"sections": [{"name": "a", "video": "a.mp4"}]}
    c = parse(base).register
    assert (c.lingbot_portrait_wh, c.lingbot_low_memory, c.lingbot_chunk) == ([384, 384], None, [])
    for bad in ({"lingbot_portrait_wh": [384]}, {"lingbot_portrait_wh": [380, 384]}, {"lingbot_portrait_wh": 384},
                {"lingbot_chunk": [30, 150]}, {"lingbot_chunk": [150, 4]}, {"lingbot_low_memory": "on"}):
        with pytest.raises(ConfigError):
            parse({**base, "register": bad})


def test_wrapper_needs_no_floorsplat():
    """It runs under LingBot's python: only the standard library and numpy may be imported."""
    import ast
    names = {(n.names[0].name if isinstance(n, ast.Import) else n.module).split(".")[0]
             for n in ast.walk(ast.parse(Path(lr.__file__).read_text(encoding="utf-8")))
             if isinstance(n, (ast.Import, ast.ImportFrom))}
    assert names - set(sys.stdlib_module_names) == {"numpy", "lingbot_map2"}
