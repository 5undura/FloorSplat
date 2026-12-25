"""Right sections broken on purpose at one image: nothing matched across it any more (as after a fast turn), and everything after it moved.
kinds: 0 nothing moved, 180 / 90 turned about the vertical at the last image before it, slide moved 3 m back along the way it faces,
bend the turn grows evenly to 25 degrees over the rest of the video (matches kept).  broken(m, up, k, kind, metre) -> model"""
import numpy as np
from floorsplat.colmap import model as cm
def rot(u, deg):
    a = np.radians(deg); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def q_of(R):
    from scipy.spatial.transform import Rotation as Ro
    x, y, z, w = Ro.from_matrix(R).as_quat(); return np.array([w, x, y, z])
def broken(m, up, k, kind, metre=1.):
    I = sorted(m.images.values(), key=lambda i: i.name); at = {im.id: j for j, im in enumerate(I)}; c0 = I[k].center; n = len(I)
    T = []
    f = I[k].R.T[:, 2]; f = f - (f @ up) * up; f /= max(np.linalg.norm(f), 1e-9)
    for j in range(n):
        if j <= k or kind == '0': T.append((np.eye(3), np.zeros(3))); continue
        if kind == 'slide': T.append((np.eye(3), -3 * metre * f)); continue
        R = rot(up, 25 * (j - k) / (n - 1 - k) if kind == 'bend' else float(kind)); T.append((R, c0 - R @ c0))
    if kind == 'bend':                                     # walked on along the turned direction
        C = np.array([i.center for i in I]); P = C.copy()
        for j in range(k + 1, n): P[j] = P[j - 1] + T[j][0] @ (C[j] - C[j - 1]); T[j] = (T[j][0], P[j] - T[j][0] @ C[j])
    ims = {}
    for j, im in enumerate(I):
        R, t = T[j]; Rn = im.R @ R.T; ims[im.id] = cm.Image(im.id, q_of(Rn), -Rn @ (R @ im.center + t), im.camera_id, im.name, im.xy, im.pid.copy())
    pts, new = {}, max(m.points, default=0) + 1
    for p in m.points.values():
        s = np.array([at[i] for i in p.track[:, 0]]); parts = [s >= 0] if kind == 'bend' else [s <= k, s > k]
        for q, sel in enumerate(parts):
            if not sel.any(): continue
            pid = p.id if q == 0 else new; new += q; R, t = T[int(np.median(s[sel]))]; tr = p.track[sel]
            pts[pid] = cm.Point3D(pid, R @ p.xyz + t, p.rgb, p.error, tr)
            for a, b in tr: ims[int(a)].pid[b] = pid
    return cm.Model(m.cameras, ims, pts)
