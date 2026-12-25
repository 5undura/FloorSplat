"""Bring back the rest of a finished section (colmap/gather.py) and compare it with the reference.

  python bring_back.py <section folder> <video> <work folder> advio <clip>.mp4.txt         (run in the work folder of ../corridor)
  python bring_back.py <section folder> <video> <work folder> slug <clip>.json <recording folder>

COLMAP = the program. The section folder (sections/<name> after register with register.gather_parts false) is not changed.
Errors are taken after fitting the largest part of the section that agrees (../silent_fold/check.py), for the images that
were in the model and the ones brought back apart. Results that gather refused are scored too.
"""
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "silent_fold"))
import check  # noqa: E402

from floorsplat.colmap import gather, model as cm  # noqa: E402


def say(what, e, r):
    if len(e):
        print(f"  {what}: {len(e)} images, median {np.median(e):.2f} m, 90% {np.percentile(e, 90):.2f} m, max {e.max():.2f} m, "
              f"off (over 1 m or 10 degrees) {((e > 1) | (r > 10)).sum()}")


def main(sec, video, work, kind, *ref):
    p, work, a = Path(sec), Path(work), types.SimpleNamespace(kind=kind, ref=ref)
    if work.exists():
        sys.exit(f"{work} exists")
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    log = open(work.with_suffix(".log"), "w")

    class Done:
        def __init__(self, code):
            self.ok = code == 0

    def colmap(*args):
        return Done(subprocess.run([os.environ["COLMAP"], *map(str, args)], stdout=log, stderr=subprocess.STDOUT).returncode)

    def save(numbers, folder):
        c, out, i = cv2.VideoCapture(video), [], 0
        while numbers and i <= max(numbers) and c.grab():
            if i in numbers:
                out.append(f"f_x_{i:06d}.jpg")
                cv2.imwrite(str(folder / out[-1]), c.retrieve()[1], [1, 95])
            i += 1
        return out

    sizes = gather.models_in(p / "colmap/sparse")
    base = gather.names_of(sizes[0][1])
    frames = {f.name for f in (p / "frames").glob("*.jpg")}
    print(p.name, len(frames), "images, models", [len(m.images) for _, m in sizes])
    say("before", *check.errors(sizes[0][1], a)[1:])
    t = time.time()
    rec = gather.gather(p / "colmap/sparse", p / "frames", p / "colmap/db.db", work, colmap, fps, save)
    print(f"  {time.time() - t:.0f} s", rec["steps"], rec.get("skipped", ""))

    def split(what, folder):
        n, e, r = check.errors(cm.read_model(folder), a)
        old, new = (np.array([x in s for x in n]) for s in (base, frames - base))
        say(f"{what}, were there", e[old], r[old])
        say(f"{what}, brought back", e[new], r[new])
    if rec["model"]:
        split("after", rec["model"])
    last = work / f"g{sum(s['how'] == 'between' for s in rec['steps']) - 1}/sparse"
    if rec["steps"] and not rec["steps"][-1]["used"] and (last / "images.bin").exists():
        split("refused", last)


if __name__ == "__main__":
    main(*sys.argv[1:])
