"""Bend straight sections on purpose and read them. synthetic.py <folder with sparse/ and images/> ...
From 33% or 80% of the video on, the poses are tilted by 5, 8 or 12 degrees about a level axis (over 3% of the images)."""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from floorsplat.colmap import bend, model as cm, pair_verify as pv

hit = {5: [], 8: [], 12: []}
for d in map(Path, sys.argv[1:]):
    m = cm.read_model(d / "sparse")
    ims = sorted(m.images.values(), key=lambda i: i.name)
    ims = ims[::max(1, len(ims) // 280)]
    C, R = np.array([i.center for i in ims]), np.array([i.R.T for i in ims])
    R = pv.level_rotation(R, C) @ R
    e = [bend.edge_planes(cv2.imread(str(d / "images" / i.name), 0), m.cameras[i.camera_id]) for i in ims]
    x = np.arange(len(ims)) / len(ims)
    for deg in hit:
        for start in (0.33, 0.8):
            for ax in "xy":
                B = Ro.from_euler(ax, (deg * np.clip((x - start) / 0.03, 0, 1))[:, None], degrees=True).as_matrix() @ R
                B = pv.level_rotation(B, C) @ B
                hit[deg].append(bend.judge([i.name for i in ims], [(n @ r.T, ln) for r, (n, ln) in zip(B, e)]).get("bend_deg", 0.0))
                print(d, deg, start, ax, hit[deg][-1], flush=True)
for deg, v in hit.items():
    print(f"{deg} deg: {sum(a >= bend.BENT_DEG for a in v)} of {len(v)} warned")
