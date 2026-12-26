"""Every loose place (colmap/seam.py) of finished registrations next to the reference: are the parts on its two sides right to each other?

  FOLDS=<folder with <floor>_walk/{clips,p}> python places.py <recordings> <floor>_walk [...]      (floors as in ../slugtrails)
Prints one line per place; the parts are cut at all loose and wrong places, and each side is fitted to the reference by itself."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).parents[1] / "silent_fold"))
import check  # noqa: E402
from floorsplat.colmap import gather, model as cm, seam  # noqa: E402


def fit(C, R, p, Rg):
    """Scale, rotation, shift (model -> reference) of the largest part that agrees. As check.errors, but returns the fit."""
    Gi, best = Rg @ np.transpose(R, (0, 2, 1)), None
    A = Ro.from_matrix(Gi)
    for i in range(0, len(C), max(1, len(C) // 60)):
        k = (A * A[i].inv()).magnitude() < np.radians(8)
        for _ in range(8):
            if k.sum() < 5:
                break
            G = Ro.from_matrix(Gi[k]).mean().as_matrix()
            Q = C @ G.T
            q, g = Q[k] - Q[k].mean(0), p[k] - p[k].mean(0)
            s = (q * g).sum() / max((q * q).sum(), 1e-12)
            t = (p[k] - s * Q[k]).mean(0)
            e = np.linalg.norm(s * Q + t - p, axis=1)
            k2 = (e < max(2.5 * np.median(e[k]), 0.3)) & (np.degrees(Ro.from_matrix(G.T @ Gi).magnitude()) < 8)
            if (k2 == k).all():
                break
            k = k2
        if k.sum() >= 5 and (best is None or k.sum() > best[0]):
            best = k.sum(), s, G, t
    return best


def apart(m, ref, at):
    """Images on each side of place at, and how far (m, degrees; median) the smaller side is off after fitting the larger one; then each side's own error."""
    ims = sorted(m.images.values(), key=lambda i: i.name)
    C, R = np.array([i.center for i in ims]), np.array([i.R.T for i in ims])
    p, Rg = check.truth(ref, [i.name for i in ims])
    first = np.array([i.name < at for i in ims])
    big = first if first.sum() * 2 >= len(ims) else ~first

    def off(on, by):
        _, s, G, t = fit(C[by], R[by], p[by], Rg[by])
        return (float(np.median(np.linalg.norm(s * C[on] @ G.T + t - p[on], axis=1))),
                float(np.median(np.degrees(Ro.from_matrix(np.transpose(Rg[on], (0, 2, 1)) @ G @ R[on]).magnitude()))))
    return int(big.sum()), int((~big).sum()), off(~big, big), off(big, big), off(~big, ~big) if (~big).sum() >= 10 else None


if __name__ == "__main__":
    rec, H = Path(sys.argv[1]), Path(os.environ["FOLDS"])
    for F in sys.argv[2:]:
        for sec in sorted((H / F / "p/sections").iterdir()):
            js = Path(os.environ.get("CLIPS", H)) / F / "clips" / f"{sec.name}.json"
            ref = SimpleNamespace(kind="slug", ref=[str(js), str(rec / F.replace("_walk", "_0"))])
            if not (sec / "colmap/mapper.done").exists() or not js.exists():
                continue
            for sp in sorted((sec / "colmap").glob("sparse*")):
                if "failed" in sp.name:
                    continue
                for k, (_, m) in enumerate(gather.models_in(sp)):
                    s = seam.check(m, sec / "colmap/db.db")
                    if "wrong" not in s:
                        continue
                    _, e, r = check.errors(m, ref)
                    print(json.dumps({"id": f"{F[:-5]} {sec.name} {sp.name[6:]} #{k}", "images": len(m.images), "off": int(((e > 1) | (r > 10)).sum()), "max": round(float(e.max()), 1),
                                      "wrong": len(s["wrong"]), "loose": len(s["loose"])}), flush=True)
                    for w in s["loose"]:
                        a, b, d, own, own2 = apart(m, ref, w["before"])
                        bad = d[0] > 1 or d[1] > 10
                        print(f"   {w['after']} -> {w['before']} for {w['for']} against {w['against']}: {a} + {b} images, {'WRONG' if bad else 'right'} {d[0]:.2f} m {d[1]:.1f} deg, "
                              f"own {own[0]:.2f} / {own2[0] if own2 else float('nan'):.2f} m", flush=True)
