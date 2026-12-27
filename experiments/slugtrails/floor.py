"""Size from the camera height on every registered section, against the reference. cwd = work folder; args: floors.
Prints the camera height the program finds, in true metres (the camera was about 1.57 m up), and whether it is sure of it."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
code, floors = (HERE / "score.py").read_text().split("if __name__=='__main__'")[0], sys.argv[1:]
E = []
for F in floors:
    sys.argv = ["score.py", F, f"{F}_walk/p", "reg"]
    g = {"__file__": str(HERE / "score.py")}
    exec(code, g)
    from floorsplat.colmap import auto_place, scale_cue
    for n in sorted(d.name for d in (Path(sys.argv[2]) / "sections").iterdir()):
        m = g["cm"].read_model(g["mdir"](n))
        im = sorted(m.images.values(), key=lambda i: i.name)
        C, R = g["cams"](im)
        M = g["fit"](C, R, *g["gt"](n, [i.name for i in im]))[0]
        L = auto_place.section_frame(m)[0]
        k = g["size"](M) / g["size"](L)
        if k <= 0:
            print(F, n, "folded, left out")
            continue
        P = list(m.points.values())
        C, X = ((np.asarray(Q) @ L[:3, :3].T + L[:3, 3]) * k for Q in (C, [p.xyz for p in P]))
        r = scale_cue.measure_floor_any_unit(C, X, np.array([len(p.track) for p in P]), 1.4)
        h = np.median(C[:, 2]) - r["floor_z"] if r.get("ok") else 1.4 / r["unit_guess"]
        sure = bool(r.get("ok")) and not r.get("unsure")
        E.append((abs(np.log(h / 1.57)), sure))
        print(F, n, f"{h:.2f} m", "" if sure else "WARNED", r.get("from", ""), "mirrored" if "mirror_depth" in r else "", flush=True)
e, s = np.array([x for x, _ in E]), np.array([x for _, x in E])
print(f"{len(e)} sections: within 10% {(e < np.log(1.1)).sum()}, over 1.3x {(e > np.log(1.3)).sum()}, of these without a warning {((e > np.log(1.3)) & s).sum()}")
