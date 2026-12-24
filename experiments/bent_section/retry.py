"""What register.bend_retries does, against the reference poses (ADVIO). Run in the work folder of ../corridor (z/, w/).
retry.py          after `floorsplat run w/p --until register`: every attempt, then first against kept
retry.py order    also takes the runs of `measure.py map <seeds>`: every order in which a section's runs could have come"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corridor"))
import gt  # noqa: E402
from floorsplat.colmap import model as cm  # noqa: E402
from floorsplat.stages.register import _bend, best_model, straight_retry  # noqa: E402


def judge(d, sparse):
    """(median m, p90 m, rotation p90 deg, share turned by 5 deg) and what register sees of one mapping."""
    path = best_model(sparse)[0]
    gt.mdir = lambda n: (path, d / "frames")
    _, _, _, e, rot, _, _ = gt.fit(d.name, np.diag([1.0, -1, -1]))
    m = cm.read_model(path)
    return ((np.median(e), np.percentile(e, 90), np.percentile(rot, 90), np.mean(rot >= 5)),
            {"images": len(m.images), "reproj_px": m.mean_reproj_error(), "bend": _bend(m, d / "frames")})


runs = {}
for d in sorted(gt.P.iterdir()):
    if not (d / "colmap/register.json").exists():
        continue
    att = json.loads((d / "colmap/register.json").read_text(encoding="utf-8")).get("pass2_attempts") or [{"chosen": True}]
    att = [a for a in att if "failed" not in a]
    R = runs[d.name] = [judge(d, d / "colmap" / a.get("moved", {}).get("sparse", "sparse")) for a in att]
    for a, (e, s) in zip(att, R):
        print(f"  {d.name:5s} seed {a.get('seed')}: {s['images']} images {s['reproj_px']:.3f} px, median {e[0]:.2f} p90 {e[1]:.2f} m, "
              f"rotation p90 {e[2]:.1f} deg, {e[3]:.0%} turned, read {s['bend'].get('bend_deg', '-')}, {a.get('seconds', '-')} s"
              f"{'  <- kept' if a.get('chosen') else ''}", flush=True)
    if sys.argv[1:] == ["order"]:
        R += [judge(d, f / "sp") for f in sorted(Path("w/seeds").glob(f"{d.name}_*"))]
if sys.argv[1:] == ["order"]:
    pairs = [y[1]["reproj_px"] < x[1]["reproj_px"] for R in runs.values() for x in R for y in R if x[0][3] >= .05 > y[0][3]]
    print(f"straight and bent run of one section: the straight one has the smaller error in {sum(pairs)} of {len(pairs)} pairs")
    for n in range(4):
        print(f"{n} retries (warned first runs only): bent, median m, p90 m, rotation p90 deg, retries used, worse by 0.1 m or 2 deg")
        for name, R in runs.items():
            out = []
            for o in itertools.permutations(R, n + 1) if len(R) > 4 else ():
                if o[0][1]["bend"].get("bent"):
                    k = next((i for i in range(1, n + 1) if straight_retry(o[0][1], o[i][1])), 0)
                    a, b = o[0][0], o[k][0]
                    out.append((b[3] >= .05, *b[:3], k or n, b[0] > a[0] + .1 or b[2] > a[2] + 2))
            if out:
                print(f"  {name:5s}", np.round(np.mean(out, 0), 2))
