"""Bend check against reference poses (ADVIO). Run in the work folder of ../corridor (z/, w/), after its registration.
measure.py map <seeds> [sections]   registers each section again with other seeds -> w/seeds/<section>_<seed>/
measure.py judge                    one line per registration, then the counts"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corridor"))
import gt  # noqa: E402
from floorsplat.colmap import bend, model as cm  # noqa: E402

X = np.diag([1.0, -1, -1])
TURNED, SHARE = 5.0, 0.05      # really bent: this many degrees off, for this share of the images


def biggest(folder):
    return max(((len(cm.read_model(d).images), str(d)) for d in folder.iterdir() if (d / "images.bin").exists()), default=(0, ""))


def judge(section, model, images):
    m = cm.read_model(model)
    old, gt.mdir = gt.mdir, lambda n: (model, images)
    try:
        _, _, _, e, rot, _, _ = gt.fit(section, X)
    finally:
        gt.mdir = old
    r = bend.check(m, images)
    really = float(np.mean(rot >= TURNED))
    kind = ("bent" if really >= SHARE else "straight", "warned" if r.get("bent") else "quiet")
    print(f"{section:5s} {len(e):4d} images  position median {np.median(e):.2f} p90 {np.percentile(e, 90):.2f} m  rotation p90 "
          f"{np.percentile(rot, 90):.1f} deg, {really:.0%} turned  read {r.get('bend_deg', r)}  {' '.join(kind)}", flush=True)
    return kind


if sys.argv[1] == "map":
    for s in sys.argv[3:] or sorted(d.name for d in gt.P.iterdir()):
        for seed in range(1, int(sys.argv[2]) + 1):
            out = Path("w/seeds") / f"{s}_{seed}" / "sp"
            out.mkdir(parents=True, exist_ok=True)
            subprocess.run(["colmap", "mapper", "--database_path", gt.P / s / "colmap/db.db", "--image_path", gt.P / s / "frames",
                            "--output_path", out, "--Mapper.random_seed", str(seed), "--Mapper.ba_global_function_tolerance", "1e-7",
                            "--Mapper.ba_local_function_tolerance", "1e-7"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
else:
    for title, runs in (("first registration", [(d.name, *gt.mdir(d.name)) for d in sorted(gt.P.iterdir())]),
                        ("other seeds", [(d.name.split("_")[0], Path(biggest(d / "sp")[1]), gt.P / d.name.split("_")[0] / "frames")
                                         for d in sorted(Path("w/seeds").glob("*_*"))])):
        print("##", title)
        k = [judge(*r) for r in runs if (r[1] / "images.bin").exists() and len(cm.read_model(r[1]).images) >= bend.MIN_IMAGES]
        for a in ("bent", "straight"):
            print(f"{a}: {sum(x == (a, 'warned') for x in k)} of {sum(x[0] == a for x in k)} warned")
