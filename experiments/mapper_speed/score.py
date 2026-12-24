"""Camera error of section models against known poses (experiment). python score.py <poses.npy> <model folder>...
poses.npy: world-from-camera 4x4 per frame number. "Quarter size": size of each quarter of the section over that of the whole;
far from 1 = the section bends."""
import sys
from pathlib import Path

import numpy as np

from floorsplat.colmap import model as cm
from floorsplat.colmap.rigid_align import umeyama

P = np.load(sys.argv[1])
for d in sys.argv[2:]:
    im = sorted(cm.read_model(Path(d)).images.values(), key=lambda i: i.name)
    C, T = np.array([i.center for i in im]), P[[int(Path(i.name).stem) for i in im]]
    s, R, t = umeyama(C, T[:, :3, 3])
    e = 100 * np.linalg.norm(s * C @ R.T + t - T[:, :3, 3], axis=1)
    rot = [np.degrees(np.arccos(np.clip((np.trace((R @ i.R.T).T @ p[:3, :3]) - 1) / 2, -1, 1))) for i, p in zip(im, T)]
    q = [umeyama(C[k], T[k, :3, 3])[0] / s for k in np.array_split(np.arange(len(im)), 4)]
    print(f"{d}: {len(im)} images, error median {np.median(e):.2f} p95 {np.quantile(e, .95):.2f} max {e.max():.1f} cm, "
          f"rotation max {max(rot):.2f} deg, quarter size {min(q):.3f} to {max(q):.3f}")
