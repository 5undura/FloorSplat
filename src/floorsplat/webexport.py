"""A folder to open in a browser: the final building in several levels of detail that load near the viewer first, with
collision, made by PlayCanvas SplatTransform (MIT, a separate program: npm install -g @playcanvas/splat-transform).

  index.html, index.js, index.css, settings.json   the viewer SplatTransform writes
  building/lod-meta.json + parts                   streamed SOG: LEVELS
  collision.voxel.json + .bin                      walls and floor for its walk mode

SplatTransform turns every PLY by 180 degrees about z (3DGS files are y-down) before its actions, so our z-up building
needs -90 degrees about x to end y-up, and a point (x, y, z) of building.ply is (-x, z, y) there.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .colmap import runner

LEVELS = ("25%", "5%")          # share of splats in the coarser levels; the first level is the full building
TESTED = "3.13.1"
LOOK = 1.5                      # the first view looks along the walked path, at a camera at least this far away (m)
BOOT = '{"contentUrl":"index.sog"}'
INSTALL = f"npm install -g @playcanvas/splat-transform@{TESTED}   (needs Node.js 22 or newer)"


class WebExportError(RuntimeError):
    pass


def to_viewer(p) -> list[float]:
    x, y, z = (float(v) for v in p)
    return [round(-x, 3), round(z, 3), round(y, 3)]


def first_view(cams: np.ndarray) -> tuple[list[float], list[float]]:
    """Position and target of the first view: where filming began, looking where it went."""
    d = np.linalg.norm(cams[:, :2] - cams[0, :2], axis=1)
    k = int(np.argmax(d >= LOOK)) if (d >= LOOK).any() else int(d.argmax())
    target = cams[k].copy() if d[k] > 1e-3 else cams[0] + [1.0, 0, 0]
    target[2] = cams[0, 2]
    return to_viewer(cams[0]), to_viewer(target)


def write(ply: Path, out: Path, cams: np.ndarray, exe: str, sh: bool = True, gpu: str | None = None,
          log=print) -> dict:
    """Writes into a new folder next to `out` and moves it there when everything worked."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise WebExportError(f"{out} already exists: choose another --out or delete it first")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}_", dir=out.parent))
    clog = out.parent / f"{out.name}.log"
    clog.unlink(missing_ok=True)

    def tool(what: str, *args) -> None:
        log(f"  {what} ...")
        r = runner.run([exe, "--no-tty", *(["-g", gpu] if gpu else []), *args], log_file=clog)
        if not r.ok:
            raise WebExportError(f"splat-transform failed at: {what} (log: {clog})")

    turn = ["--rotate=-90,0,0", "--filter-nan", *([] if sh else ["--filter-harmonics", "0"])]
    try:
        levels = [ply]
        for i, share in enumerate(LEVELS, 1):
            levels.append(tmp / f"level{i}.ply")
            tool(f"level {i} ({share} of the splats)", ply, levels[-1], "--decimate", share)
        tagged = [a for i, f in enumerate(levels) for a in (f, "--tag-lod", str(i))]
        site = tmp / "site"
        (site / "building").mkdir(parents=True)
        tool("streamed building", *tagged, site / "building" / "lod-meta.json", *turn)
        pos, target = first_view(np.asarray(cams, float))
        walls = gpu != "cpu"            # SplatTransform makes collision on a GPU only
        if not walls:
            log("  no collision data without a GPU: walk mode will not stop at walls")
        else:
            tool("collision", ply, "--rotate=-90,0,0", "--filter-nan", site / "collision.voxel.json",
                 f"--seed-pos={','.join(map(str, pos))}", "--voxel-external-fill")
        tool("viewer", "--unbundled", levels[-1], site / "index.html", *turn)
        html = (site / "index.html").read_text(encoding="utf-8")
        if html.count(BOOT) != 1:
            raise WebExportError(f"the viewer of this splat-transform version is not the one expected (tested: {TESTED})")
        boot = json.dumps({"contentUrl": "building/lod-meta.json",
                           **({"collisionUrl": "collision.voxel.json"} if walls else {})})
        (site / "index.html").write_text(html.replace(BOOT, boot), encoding="utf-8")
        (site / "index.sog").unlink()
        st = json.loads((site / "settings.json").read_text(encoding="utf-8"))
        st["cameras"] = [{"initial": {"position": pos, "target": target, "fov": 75}}]
        (site / "settings.json").write_text(json.dumps(st), encoding="utf-8")
        if out.exists():
            out.rmdir()                 # empty, checked above
        shutil.move(str(site), str(out))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    counts = json.loads((out / "building" / "lod-meta.json").read_text(encoding="utf-8")).get("counts")
    return {"bytes": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()), "counts": counts, "log": clog}
