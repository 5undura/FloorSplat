"""Does noise behind the walls make them opaque? One finished section, several short finetunes, one table.

  python experiments/noise_wall/run.py --project <P> --section <S> --out <O> [--arms plain static noise]
        [--rounds 5 --iters 400 --polish 800] [--brush-noise <patched brush>]

Every arm starts from the trained and cleaned PLY before the fill stage (fill puts photo-coloured discs 1.5 cm behind the
walls: they would hide the noise and count as coverage of the wall) and trains rounds x iters steps
plus polish steps without noise (they win back part of the picture quality), with the finetune settings:
  plain    nothing added
  static   noise splats behind the walls, same colours in every round
  noise    noise splats behind the walls, new colours each round (unmodified Brush: colours are fixed within a round)
  patched  needs --brush-noise, a Brush built with brush-noise.patch (README.md): colours change every step, one run
Brush holds out every 8th image (the source PLY may have been trained on them: compare arms with each other, not with
earlier numbers). Noise is removed from every result before it is measured; the scores come from the polish steps.
<O>/result.json and result.md: held-out PSNR / SSIM, and vrview (share of looks at a wall with < 50% / < 90% coverage on
the wall itself). Nothing in the project is written.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from floorsplat import plyio  # noqa: E402
from floorsplat.colmap import model as cm, runner  # noqa: E402
from floorsplat.project import Project  # noqa: E402
from floorsplat.stages import finetune as ft  # noqa: E402
from floorsplat.stages.link import section_data  # noqa: E402
from floorsplat.stages.snap import best_ply, chain_flags, fitted_planes, load_planes  # noqa: E402
from floorsplat.trainers.brush import Brush  # noqa: E402
from floorsplat.walls import detect, noise, vrview  # noqa: E402


def metric_frame(d: dict) -> np.ndarray:
    """Model -> metric frame: detected planes carry one, plan-registered sections already are metric."""
    f = (d.get("frame") or {}).get("matrix_4x4") if isinstance(d.get("frame"), dict) else None
    return np.asarray(f, float) if f is not None else np.eye(4)


def measure(ply: plyio.GaussianPly, planes, model, F) -> dict:
    ims = list(model.images.values())
    views = vrview.vr_views(planes, np.array([im.center for im in ims]), np.array([im.R for im in ims]))
    r = vrview.vr_seethrough(plyio.transform(ply, F), planes, views)
    return {k: v for k, v in r.items() if k != "faces"}


def train(exe, data: Path, ply: plyio.GaussianPly, out: Path, preset, s0: int, iters: int, fc, extra=()) -> tuple[plyio.GaussianPly, dict]:
    out.mkdir(parents=True)
    plyio.write(out / "in.ply", ply)
    view = out / "data"
    ft.build_data_view(data, view, out / "in.ply")
    ad = Brush()
    cmd = ad.finetune_command(exe, view, out, preset, s0, iters, fc.lr_mean, fc.lr_scale, False, eval_split=True) + list(extra)
    try:
        r = runner.run(cmd, log_file=out / "train_log.txt")
    finally:
        ft.remove_data_view(view)
        shutil.rmtree(view, ignore_errors=True)
    res = ad.find_result(out)
    if not r.ok or res is None:
        raise SystemExit(f"Brush failed (code {r.code}), see {out / 'train_log.txt'}: {' / '.join(r.tail[-3:])}")
    got, ev = plyio.read(res), ad.evaluate(out, data) or {}
    for f in (out / "in.ply", res):
        f.unlink()
    return got, {k: ev.get(k) for k in ("psnr", "ssim", "n_eval")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--section", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=["plain", "static", "noise"], choices=["plain", "static", "noise", "patched"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--brush-noise", help="Brush built with noise.patch (arm patched)")
    ap.add_argument("--polish", type=int, default=800)
    a = ap.parse_args(argv)
    if a.polish < 1:
        ap.error("--polish must be at least 1: the scores without noise come from it")
    if "patched" in a.arms and not a.brush_noise:
        ap.error("the patched arm needs --brush-noise")
    pr, out = Project(Path(a.project)), Path(a.out)
    p = dict((s.name, q) for s, q in pr.sections())[a.section]
    run_dir = p.latest_train_run(pr.cfg.train.trainer, pr.cfg.train.preset)
    src, data = best_ply(run_dir, *chain_flags(pr, p)), section_data(p)
    if not src.exists():
        print(f"no trained PLY for {a.section} ({src})")
        return 1
    allp, fit, d = load_planes(p)
    F = metric_frame(d)
    planes = fitted_planes(allp, fit)
    if not planes:
        print(f"{a.section}: no wall planes fitted to this section, nothing to put noise behind")
        return 1
    if not np.allclose(F, np.eye(4)):
        planes = detect.to_frame(planes, F)
    model = detect.transform_model(cm.read_model(data / "sparse" / "0"), F)
    base = plyio.read(src)
    P, N, rec = noise.positions(planes, model)
    metric = noise.splats(P, N, base.names, 0)
    back = detect.invert(F)
    unit = float(np.cbrt(np.linalg.det(back[:3, :3])))          # model units per metre
    nz = plyio.transform(metric, back)
    preset = Brush().presets()[pr.cfg.train.preset]
    s0 = ft.start_iter(run_dir, preset.iters)
    fc, exe = pr.cfg.finetune, pr.cfg.tools.brush
    out.mkdir(parents=True, exist_ok=True)
    f = out / "result.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    key = {"input": str(src), "mtime": src.stat().st_mtime, "rounds": a.rounds, "iters": a.iters, "polish": a.polish}
    if res.get("run") != key:
        res = {"run": key, "splats": base.n, "noise": {**rec, "splats": nz.n}, "planes": len(planes), "arms": {}}
    print(f"{a.section}: {base.n:,} splats, {len(planes)} planes, {nz.n:,} noise splats ({rec['carved']:,} carved)")
    if "start" not in res["arms"]:
        res["arms"]["start"] = {"vr": measure(base, planes, model, F)}
    for arm in a.arms:
        if arm in res["arms"]:
            continue
        w = out / arm
        if w.exists():
            shutil.rmtree(w)                                     # unfinished earlier run of this script
        cur, t0 = base, time.time()
        if arm == "patched":
            w.mkdir()
            plyio.write(w / "noise.ply", nz)
            n = a.rounds * a.iters
            cur, ev = train(a.brush_noise, data, base, w / "r1", preset, s0, n + a.polish, fc,
                            ["--noise-ply", str((w / "noise.ply").resolve()), "--noise-end-iter", str(s0 + n)])
        else:
            for k in range(a.rounds):
                x = plyio.GaussianPly(nz.data.copy(), [])
                if arm == "noise":
                    noise.recolour(x.data, k)
                both = cur if arm == "plain" else plyio.concat([cur, x])
                got, ev = train(exe, data, both, w / f"r{k + 1}", preset, s0 + k * a.iters, a.iters, fc)
                cur = got if arm == "plain" else noise.strip(got, cur.n, x, 0.05 * unit)
                print(f"  {arm} round {k + 1}/{a.rounds}: held-out PSNR {ev['psnr']}" + ("" if arm == "plain" else " (noise in the picture)") + f"", flush=True)
            cur, ev = train(exe, data, cur, w / "polish", preset, s0 + a.rounds * a.iters, a.polish, fc)
        plyio.write(w / "splat.ply", cur)
        res["arms"][arm] = {**ev, "minutes": round((time.time() - t0) / 60, 1), "translucent": plyio.stats(cur)["translucent_ratio"],
                            "vr": measure(cur, planes, model, F)}
        f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    lines = ["| Arm | PSNR | SSIM | Minutes | % of looks with < 50% / < 90% coverage on the surface |", "|---|---|---|---|---|"]
    for n, r in res["arms"].items():
        v = " ".join(f"{k} {r['vr'][k + '_pct_5']} / {r['vr'][k + '_pct_9']}" for k in ("walls", "floor", "ceiling", "all")
                     if r["vr"].get(k + "_pct_5") is not None)
        lines.append(f"| {n} | {r.get('psnr', '-')} | {r.get('ssim', '-')} | {r.get('minutes', '-')} | {v} |")
    (out / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
