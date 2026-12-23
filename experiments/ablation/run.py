"""Ablation runner (paper experiment 4): one folder per setting, several seeds, same held-out images everywhere.

  python experiments/ablation/run.py refs <linked project> <out.json> [--points=x,y;x,y]
      held-out image names (joint.holdout_names on the link model) and the fog points, tied to the anchor section
  python experiments/ablation/run.py copy <src> <dst> [--drop link merged/parts ...]
      new project folder: images, PLYs and models are hard links (little extra disk), image junctions point into it
  python experiments/ablation/run.py run <project> --refs refs.json --seeds 0 1 2 [--stage joint|train]
      reruns from the stage once per seed (Brush --seed) and keeps each run in <project>/seeds/s<N>/

Why the held-out list is fixed: joint picks its chunks from the contacts, which a run without link does not have, so
each setting would be scored on other images. Fog is counted at the same physical points in every setting: they are
stored relative to one anchor section, because building coordinates (origin, scale) differ between placements.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from floorsplat.fsutil import is_dir_link, rmtree_force
from floorsplat.project import Project
from floorsplat.stages import joint as joint_stage
from floorsplat.stages import qa

SHARED = {".jpg", ".jpeg", ".png", ".ply", ".bin", ".db"}   # big files, replaced but never edited in place
RADIUS_M = 0.6           # qa.door_fog_radius default, metres


def similarity_scale(M: np.ndarray) -> float:
    return float(np.cbrt(np.linalg.det(np.asarray(M, float)[:3, :3])))


def move_points(xy, M_ref, M) -> tuple[list[list[float]], float]:
    """Reference building xy (floor z = 0) -> the building coordinates of another placement, through the anchor
    section both contain. Returns (points, scale of the radius)."""
    T = np.asarray(M, float) @ np.linalg.inv(np.asarray(M_ref, float))
    P = np.array([[x, y, 0.0, 1.0] for x, y in xy]).reshape(-1, 4) @ T.T
    return P[:, :2].tolist(), similarity_scale(T)


def copy_project(src: Path, dst: Path, drop=()) -> int:
    """Copy with hard links for the big files. Folder junctions / links inside src are remade to point into dst."""
    src, dst = Path(src).resolve(), Path(dst).resolve()
    if dst.exists():
        raise SystemExit(f"{dst} exists already")
    skip = {src / d for d in (*drop, "logs", "seeds")}
    links, n = [], 0
    for root, dirs, files in os.walk(src):
        r = Path(root)
        out = dst / r.relative_to(src)
        out.mkdir(parents=True, exist_ok=True)
        for d in list(dirs):
            p = r / d
            if p in skip or d.startswith("joint_prev"):
                dirs.remove(d)
            elif is_dir_link(p):
                links.append((out / d, p.resolve()))
                dirs.remove(d)
        for f in files:
            if r == src and (f in ("qa.json", "report.html") or f.startswith("run_") or f.endswith(".log")):
                continue
            if (r / f).suffix.lower() in SHARED:
                os.link(r / f, out / f)
            else:
                shutil.copy2(r / f, out / f)           # may be rewritten in place: never share it with the source
            n += 1
    for link, target in links:
        t = dst / target.relative_to(src) if target.is_relative_to(src) else target
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(t), str(link))
        else:
            link.symlink_to(t, target_is_directory=True)
    return n


def edit_yaml(root: Path, changes: dict) -> None:
    """changes = {"joint.layout": "merge", ...}"""
    p = Path(root) / "project.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    for k, v in changes.items():
        sec, key = k.split(".")
        d.setdefault(sec, {})[key] = v
    p.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")


def anchor_matrix(pr, anchor: str) -> np.ndarray:
    """The anchor section's placement in the final PLY: what joint used, else merge's."""
    src, final, merge = joint_stage.placement(pr)
    return final[anchor] if pr.cfg.joint.enabled else merge[anchor]


def make_refs(root: Path, points, anchor: str, unit: float = 1.0) -> dict:
    from floorsplat.colmap import model as cm
    pr = Project(root)
    src, final, _ = joint_stage.placement(pr)
    if src != "link":
        raise SystemExit("refs need a linked project")
    held, chunks = joint_stage.holdout_names(pr, cm.read_model(pr.link_model), 0.1, 3)
    contacts = [c["xy"] for c in json.loads(pr.link_json.read_text(encoding="utf-8")).get("contacts", [])]
    return {"anchor": anchor, "anchor_matrix": final[anchor].tolist(), "radius": RADIUS_M / unit, "held_out": held,
            "chunks": chunks, "points": {"plan_doors": points, "contacts": contacts}}


def fog(pr, ply: Path, refs: dict) -> dict:
    M = anchor_matrix(pr, refs["anchor"])
    out = {}
    for kind, xy in refs["points"].items():
        if xy:
            P, s = move_points(xy, refs["anchor_matrix"], M)
            per = qa.door_fog(ply, [(str(i), *p) for i, p in enumerate(P)], refs["radius"] * s)
            out[kind] = {"per_point": list(per.values()), "total": sum(per.values())}
    return out


def section_psnr(pr, names) -> dict:
    """Mean held-out PSNR per section over the pinned images. joint/holdout.json keeps only the overall mean, which
    hides a badly placed section behind the others."""
    from floorsplat.trainers.metrics import compare_dir
    hd = pr.joint / "data_holdout"
    split = json.loads((hd / "split.json").read_text(encoding="utf-8"))
    old = {Path(new).stem: o for new, o in split["rename"].items()}
    dirs = sorted((pr.joint / "holdout").glob("eval_*"), key=lambda d: int(d.name.split("_")[-1]))
    names, out = set(names), {}
    for r in compare_dir(dirs[-1], hd / "images") if dirs else []:
        o = old.get(Path(r[0]).stem)
        if o in names:
            out.setdefault(o.split("__")[0], []).append(r[1])
    return {k: {"psnr": round(sum(v) / len(v), 2), "n": len(v)} for k, v in sorted(out.items())}


def collect(root: Path, refs: dict, seed: int, minutes: float) -> dict:
    pr = Project(root)
    ply = pr.final_ply()
    h = qa.ply_health(ply)
    rec = {"seed": seed, "minutes": round(minutes, 1), "ply": str(ply), "splats": h["count"],
           "translucent": h["translucent_ratio"], "fog": fog(pr, ply, refs)}
    hp = pr.joint / "holdout.json"
    if pr.cfg.joint.enabled and hp.exists():
        ho = json.loads(hp.read_text(encoding="utf-8"))
        rec.update(psnr=ho.get("psnr"), n_eval=ho.get("n_eval"), held_out=ho.get("held_out"))
        rec["psnr_sections"] = section_psnr(pr, refs["held_out"])
    return rec


def staged_cli(argv: list[str], refs: dict) -> int:
    """`floorsplat <argv>` in this process with the fixed held-out list."""
    from floorsplat import cli

    def fixed(pr, model, frac, chunks):
        names = {im.name for im in model.images.values()}
        held = [n for n in refs["held_out"] if n in names]
        print(f"ablation: fixed held-out list, {len(held)} of {len(refs['held_out'])} images in this model")
        return held, refs["chunks"]
    joint_stage.holdout_names = fixed
    return int(cli.main(argv) or 0)


def run_seeds(root: Path, refs_path: Path, seeds, stage: str) -> int:
    root = Path(root).resolve()
    refs = json.loads(Path(refs_path).read_text(encoding="utf-8"))
    for seed in seeds:
        keep = root / "seeds" / f"s{seed}"
        if (keep / "result.json").exists():
            print(f"{root.name} seed {seed}: already done")
            continue
        keep.mkdir(parents=True, exist_ok=True)
        edit_yaml(root, {f"{stage}.extra_args": ["--seed", str(seed)]})
        t = time.time()
        with open(keep / "run.log", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, __file__, "_cli", str(refs_path), "run", str(root), "--trust",
                                "--rerun", stage], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f"{root.name} seed {seed}: FAILED (exit {r.returncode}), see {keep / 'run.log'}")
            return r.returncode
        rec = collect(root, refs, seed, (time.time() - t) / 60)
        for f in (root / "qa.json", root / "joint" / "joint.json", root / "joint" / "holdout.json"):
            if f.exists():
                shutil.copy2(f, keep / f.name)
        (keep / "building.ply").unlink(missing_ok=True)
        os.link(rec["ply"], keep / "building.ply")
        for d in root.glob("joint_prev_*"):       # this script's own previous seed, already kept above
            rmtree_force(d)
        (keep / "result.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({"project": root.name, **rec}), flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_cli"]:
        return staged_cli(argv[2:], json.loads(Path(argv[1]).read_text(encoding="utf-8")))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("refs")
    a.add_argument("project", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--anchor", default="corridor2")
    a.add_argument("--points", default="", help="fog points --points=x,y;x,y in the project's linked coordinates")
    a.add_argument("--unit", type=float, default=1.0,
                   help="metres per unit of the project (without a floor plan the units are not metres)")
    a = sub.add_parser("copy")
    a.add_argument("src", type=Path)
    a.add_argument("dst", type=Path)
    a.add_argument("--drop", nargs="*", default=[])
    a.add_argument("--set", nargs="*", default=[], help="section.key=value (YAML value)")
    a = sub.add_parser("run")
    a.add_argument("project", type=Path)
    a.add_argument("--refs", type=Path, required=True)
    a.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a.add_argument("--stage", choices=["joint", "train"], default="joint")
    x = ap.parse_args(argv)
    if x.cmd == "refs":
        pts = [[float(v) for v in p.split(",")] for p in x.points.split(";") if p]
        x.out.write_text(json.dumps(make_refs(x.project, pts, x.anchor, x.unit), indent=1), encoding="utf-8")
        return 0
    if x.cmd == "copy":
        print(f"{copy_project(x.src, x.dst, x.drop):,} files linked")
        edit_yaml(x.dst, {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in x.set)})
        return 0
    return run_seeds(x.project, x.refs, x.seeds, x.stage)


if __name__ == "__main__":
    raise SystemExit(main())
