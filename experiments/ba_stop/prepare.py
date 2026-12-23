"""Cut a registered flat into 5 pieces and move each. Env FLAT_WORK = the folder of experiments/rigid_align.
args: model, out folder, standard deviation of the shift (m), turn (deg) and size (share), seed."""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from floorsplat.colmap import model as cm, rigid_align as ra  # noqa: E402

shift, turn, size = map(float, sys.argv[3:6])
rng = np.random.default_rng(int(sys.argv[6]))
P = np.load(Path(os.environ["FLAT_WORK"]) / "P.npy")
m = cm.read_model(Path(sys.argv[1]))
ims = sorted(m.images.values(), key=lambda i: i.name)
s = ra.umeyama(np.array([i.center for i in ims]), np.array([P[int(i.name[:6]), :3, 3] for i in ims]))[0]     # m per unit
out = {}
for k in range(5):
    J = ims[k * len(ims) // 5:(k + 1) * len(ims) // 5]
    c = np.mean([i.center for i in J], 0)
    R, g, t = np.eye(3), 1.0, np.zeros(3)
    if k:                                                    # 1.7: per axis -> length
        R = Rotation.from_rotvec(rng.normal(0, 1, 3) * np.radians(turn) / 1.7).as_matrix()
        g, t = 1 + rng.normal(0, size), rng.normal(0, shift / s / 1.7, 3)
    for i in J:
        Rn = i.R @ R.T
        out[i.id] = cm.Image(i.id, Rotation.from_matrix(Rn).as_quat()[[3, 0, 1, 2]], -Rn @ (c + g * R @ (i.center - c) + t),
                             i.camera_id, i.name)
Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
cm.write_model(cm.Model(m.cameras, out, {}), Path(sys.argv[2]))
