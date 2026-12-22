"""Run walk.py over several InteriorGS scenes and collect one table (for the paper's synthetic placement results).

  python batch_eval.py run   --work <W> --scenes <scene folder or .ply> [<scene> ...] [--until link]
        [--sections 3 --overlap 0.3 --size 640x360 --workers N]
      for each scene, in <W>/<scene name>/: walk.py plan -> render -> init -> floorsplat run --until <stage>
      -> walk.py score (merge placement, and link placement when link ran). Every step is skipped when its output
      is there already, so a stopped batch resumes. A failed scene is recorded in its status.json and the batch goes on.
  python batch_eval.py table --work <W>
      <W>/summary.csv and <W>/summary.md from every scene's score.json / score_link.json / status.json.

The scenes themselves stay outside the repository (InteriorGS terms: non-commercial research, no redistribution).
Needs COLMAP and Brush found by `floorsplat init` (or set them in each project.yaml before `run` continues).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

COLUMNS = ["scene", "stage", "sections", "registered", "scale_error_pct", "tilt_deg", "median_error_m",
           "max_offset_m", "max_yaw_deg", "max_scale_dev_pct", "f1_5cm", "chamfer_cm", "link_warnings", "status"]


def scene_name(scene: Path) -> str:
    return scene.stem if scene.suffix.lower() == ".ply" else scene.name


def floorsplat_run(project: Path, until: str) -> int:
    """`floorsplat run` in a child process (its own log; finished stages are skipped)."""
    return subprocess.call([sys.executable, "-m", "floorsplat", "run", str(project), "--until", until, "--trust"])


def run_scene(scene: Path, work: Path, a, walk=None, run=floorsplat_run) -> dict:
    """One scene through every step. Returns its status record (also written to <out>/status.json)."""
    if walk is None:
        import walk
    out = work / scene_name(scene)
    proj = out / "project"
    out.mkdir(parents=True, exist_ok=True)
    st = {"scene": str(scene), "until": a.until, "steps": {}}

    def step(name, done: bool, fn) -> bool:
        if done:
            st["steps"][name] = "kept"
            return True
        t0 = time.time()
        try:
            rc = fn()
        except Exception as e:                      # a research batch: record and go on with the next scene
            rc, st["error"] = 1, f"{name}: {type(e).__name__}: {e}"
        st["steps"][name] = "ok" if rc == 0 else "failed"
        st.setdefault("seconds", {})[name] = round(time.time() - t0, 1)
        return rc == 0

    ns = argparse.Namespace
    ok = (step("plan", (out / "walk.json").exists(),
               lambda: walk.cmd_plan(ns(scene=str(scene), out=str(out), sections=a.sections, overlap=a.overlap,
                                        step=a.step, cam_height=a.cam_height, floor=None, seed=a.seed,
                                        clear=a.clear, cover=a.cover)))
          and step("render", (out / "photos").is_dir() and "render" in json.loads(
                       (out / "walk.json").read_text(encoding="utf-8")),
                   lambda: walk.cmd_render(ns(out=str(out), size=a.size, hfov=a.hfov, workers=a.workers, every=1)))
          and step("init", (proj / "project.yaml").exists(),
                   lambda: walk.cmd_init(ns(out=str(out), project=str(proj))))
          and step("floorsplat", False, lambda: run(proj, a.until)))
    if ok:
        step("score_merge", False, lambda: walk.cmd_score(ns(out=str(out), project=str(proj), ply=None,
                                                             no_geometry=a.no_geometry, stage="merge")))
        if (proj / "link" / "link.json").exists():            # Project.link_json, without parsing project.yaml
            step("score_link", False, lambda: walk.cmd_score(ns(out=str(out), project=str(proj), ply=None,
                                                                no_geometry=a.no_geometry, stage="link")))
    st["ok"] = ok and all(v != "failed" for v in st["steps"].values())
    (out / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


def row(scene: str, stage: str, res: dict, link: dict | None, status: str) -> dict:
    b, secs = res["building"], res["sections"].values()
    others = [s for n, s in res["sections"].items() if n != res.get("reference")]
    g = res.get("geometry") or {}
    return {"scene": scene, "stage": stage, "sections": len(res["sections"]),
            "registered": f"{res['frames_registered']}/{res['frames_total']}",
            "scale_error_pct": b["scale_error_pct"], "tilt_deg": b["tilt_deg"], "median_error_m": b["median_error_m"],
            "max_offset_m": max((s["offset_m"] for s in others), default=0.0),
            "max_yaw_deg": max((s["yaw_deg"] for s in others), default=0.0),
            "max_scale_dev_pct": round(max((abs(s["scale_ratio"] - 1) * 100 for s in secs), default=0.0), 2),
            "f1_5cm": g.get("f1", ""), "chamfer_cm": round(g["chamfer_l1_m"] * 100, 2) if "chamfer_l1_m" in g else "",
            "link_warnings": len(link.get("warnings", [])) if (link is not None and stage == "link") else "",
            "status": status}


def collect_rows(work: Path) -> list[dict]:
    rows = []
    for d in sorted(p for p in work.iterdir() if p.is_dir()):
        stp = d / "status.json"
        st = json.loads(stp.read_text(encoding="utf-8")) if stp.exists() else {}
        status = "ok" if st.get("ok") else (st.get("error") or ", ".join(
            k for k, v in st.get("steps", {}).items() if v == "failed") or "not run")
        lj = d / "project" / "link" / "link.json"
        link = json.loads(lj.read_text(encoding="utf-8")) if lj.exists() else None
        found = False
        for stage, f in (("merge", d / "score.json"), ("link", d / "score_link.json")):
            if f.exists():
                rows.append(row(d.name, stage, json.loads(f.read_text(encoding="utf-8")), link, status))
                found = True
        if not found and st:
            rows.append({c: "" for c in COLUMNS} | {"scene": d.name, "status": status})
    return rows


def write_table(work: Path, rows: list[dict]) -> None:
    with open(work / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(COLUMNS) + " |", "|" + " --- |" * len(COLUMNS)]
    md += ["| " + " | ".join(str(r[c]) for c in COLUMNS) + " |" for r in rows]
    (work / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def cmd_run(a) -> int:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i, sc in enumerate(a.scenes, 1):
        print(f"[{i}/{len(a.scenes)}] {sc}", flush=True)
        st = run_scene(Path(sc), work, a)
        failed += not st["ok"]
        print(f"  {'ok' if st['ok'] else 'FAILED'}: " + ", ".join(f"{k} {v}" for k, v in st["steps"].items()), flush=True)
    write_table(work, collect_rows(work))
    print(f"{len(a.scenes) - failed}/{len(a.scenes)} scenes ok; table in {work / 'summary.md'}")
    return 1 if failed else 0


def cmd_table(a) -> int:
    work = Path(a.work)
    rows = collect_rows(work)
    write_table(work, rows)
    print(f"{len(rows)} rows -> {work / 'summary.csv'}, {work / 'summary.md'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--scenes", nargs="+", required=True)
    r.add_argument("--until", default="link", help="last floorsplat stage (link: placement; qa: also the final PLY)")
    r.add_argument("--sections", type=int, default=3)
    r.add_argument("--overlap", type=float, default=0.3)
    r.add_argument("--step", type=float, default=0.15)
    r.add_argument("--clear", type=float, default=0.4, help="walk.py plan: distance to walls and furniture (m)")
    r.add_argument("--cover", type=float, default=2.0, help="walk.py plan: waypoint spacing (m)")
    r.add_argument("--cam-height", type=float, default=1.4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--size", default="640x360")
    r.add_argument("--hfov", type=float, default=75.0)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--no-geometry", action="store_true", help="score placement only")
    t = sub.add_parser("table")
    t.add_argument("--work", required=True)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
