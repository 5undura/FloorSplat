"""Reference error of registered models next to what colmap/blocked.py says. No database needed.

  python score.py advio <clip>.mp4.txt <model...>                   (run in the work folder of ../corridor)
  python score.py slug <clip>.json <recording folder> <model...>    (clips as in ../slugtrails)
  python score.py apt0 <folder with *.pose.txt> <model...>
  python score.py none <model...>                                   (no reference)
  ... --break       also break each model on purpose (made.py) at 30, 50 and 70% of the video"""
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "silent_fold"))
import check  # noqa: E402
import blocked  # noqa: E402
from floorsplat.colmap import auto_place, model as cm  # noqa: E402

args = [a for a in sys.argv[1:] if a != "--break"]
kind, args = args[0], args[1:]
n = {"advio": 1, "slug": 2, "apt0": 1, "none": 0}[kind]
for d in args[n:]:
    m = cm.read_model(Path(d))
    off = ""
    if n:
        _, e, r = check.errors(m, Namespace(kind=kind, ref=args[:n]))
        off = f"{((e > 1) | (r > 10)).sum()} off by over 1 m or 10 degrees, max {np.nanmax(e):.1f} m, "
    t = time.process_time()
    print(f"{d}: {len(m.images)} images, {off}{blocked.check(m)} {time.process_time() - t:.0f} s", flush=True)
    if "--break" in sys.argv:
        from made import broken
        M = auto_place.section_frame(m)[0]
        s = np.cbrt(np.linalg.det(M[:3, :3]))
        for how in ("0", "180", "90", "slide", "bend"):
            print("  ", how, [blocked.check(broken(m, M[2, :3] / s, int(len(m.images) * f), how, 1 / s)).get("blocked")
                              for f in (.3, .5, .7)], flush=True)
