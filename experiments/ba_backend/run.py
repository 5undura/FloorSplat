"""How much faster is the GPU bundle adjustment (Caspar), and does it give the same building?

  python experiments/ba_backend/run.py --project <P with a finished link> --out <O> --colmap <colmap with Caspar>
        [--shift-cm 0]

Takes the linked building (link/building/sparse/0 + link/db.db), triangulates it once, then runs the same bundle
adjustment (intrinsics fixed, as in the link stage) on CASPAR and on Ceres and compares the cameras after a similarity
fit. A finished building starts at the answer, so --shift-cm first moves every camera by a random amount: use it
(e.g. 3) for a time closer to a real link. Nothing in the project is written. <O>/result.json
Keep Caspar only if it is at least 2x faster, cameras agree (median < 1 cm, max < 5 cm) and the error is not higher.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from floorsplat.colmap import model as cm  # noqa: E402
from floorsplat.colmap.revisit import umeyama  # noqa: E402
from floorsplat.colmap.sfm_link import TRI_ARGS  # noqa: E402

FIXED = ["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
         "--BundleAdjustment.refine_extra_params", "0"]


def call(log: Path, *cmd) -> float:
    t = time.time()
    with open(log, "ab") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"{cmd[1]} failed (code {r.returncode}), see {log}")
    return time.time() - t


def reproj(exe, model: Path) -> float | None:
    r = subprocess.run([str(exe), "model_analyzer", "--path", str(model)], capture_output=True, text=True, errors="replace")
    m = re.search(r"Mean reprojection error:\s*([\d.]+)", r.stdout + r.stderr)
    return float(m.group(1)) if m else None


def shifted(m: cm.Model, sigma: float, seed: int = 0) -> cm.Model:
    rng = np.random.default_rng(seed)
    ims = {k: cm.Image(im.id, im.q, im.t - im.R @ rng.normal(0, sigma, 3), im.camera_id, im.name, im.xy, im.pid)
           for k, im in m.images.items()}
    return cm.Model(m.cameras, ims, m.points)


def difference(a: Path, b: Path) -> dict:
    """Camera centre distances (cm) of b to a after a similarity fit."""
    A = {im.name: im.center for im in cm.read_images(a).values()}
    B = {im.name: im.center for im in cm.read_images(b).values()}
    n = sorted(A.keys() & B.keys())
    P, Q = np.array([A[k] for k in n]), np.array([B[k] for k in n])
    s, R, t = umeyama(Q, P)
    d = 100 * np.linalg.norm(s * Q @ R.T + t - P, axis=1)
    return {"cameras": len(n), "median_cm": round(float(np.median(d)), 3), "p95_cm": round(float(np.quantile(d, .95)), 3),
            "max_cm": round(float(d.max()), 3), "scale": round(float(s), 6)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--shift-cm", type=float, default=0.0)
    a = ap.parse_args(argv)
    link, out, exe = Path(a.project) / "link", Path(a.out), Path(a.colmap)
    out.mkdir(parents=True, exist_ok=False)
    m = cm.read_model(link / "building" / "sparse" / "0")
    if a.shift_cm:
        m = shifted(m, a.shift_cm / 100)
    cm.write_model(m, out / "start")
    log = out / "colmap.log"
    (out / "tri").mkdir()
    res = {"images": len(m.images), "shift_cm": a.shift_cm, "colmap": str(exe)}
    # a copy: COLMAP opens the database for writing
    shutil.copy2(link / "db.db", out / "db.db")
    res["triangulate_s"] = round(call(log, exe, "point_triangulator", "--database_path", out / "db.db", "--image_path",
                                      link / "img_all", "--input_path", out / "start", "--output_path", out / "tri",
                                      "--clear_points", "1", *TRI_ARGS), 1)
    (out / "db.db").unlink()
    res["start_px"] = reproj(exe, out / "tri")
    for name, extra in (("caspar", ["--BundleAdjustment.backend", "CASPAR"]), ("ceres", [])):
        (out / name).mkdir()
        t = call(log, exe, "bundle_adjuster", "--input_path", out / "tri", "--output_path", out / name, *FIXED, *extra)
        res[name] = {"seconds": round(t, 1), "px": reproj(exe, out / name), "moved": difference(out / "tri", out / name)}
        print(name, json.dumps(res[name]), flush=True)
        (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["speedup"] = round(res["ceres"]["seconds"] / max(res["caspar"]["seconds"], 1e-9), 2)
    res["caspar_vs_ceres"] = difference(out / "ceres", out / "caspar")
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("speedup", "caspar_vs_ceres")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
