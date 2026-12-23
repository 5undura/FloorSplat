"""Camera error against the sensor, and distance to the first model given. Env FLAT_WORK, args: COLMAP models."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorsplat.colmap import model as cm, rigid_align as ra  # noqa: E402

P, first = np.load(Path(os.environ["FLAT_WORK"]) / "P.npy"), None
for d in sys.argv[1:]:
    ims = sorted(cm.read_model(Path(d)).images.values(), key=lambda i: i.name)
    C, T = np.array([i.center for i in ims]), np.array([P[int(i.name[:6]), :3, 3] for i in ims])
    s, R, t = ra.umeyama(C, T)
    X = s * C @ R.T + t
    first = X if first is None else first
    e = 100 * np.linalg.norm(X - T, axis=1)
    print(f"{d}: median {np.median(e):.2f} cm, p95 {np.quantile(e, .95):.2f} | moved {100 * np.linalg.norm(X - first, axis=1).max():.2f} cm")
