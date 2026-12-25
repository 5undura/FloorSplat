"""Do two parts of a section sit wrongly against each other? Judged from images filmed right after each other, without any reference.

In look-alike corridors the mapper can lay the rest of a video on the wrong place, every image registered with a small
error: matches to a place that only looks the same outvote the few true ones to the images just before. Those few are
still in the database, and they say how the camera really turned (experiments/silent_fold).

1 pairs   matched images at most NEAR apart in the video. The relative rotation of each from its matches alone
2 cuts    for every place between two consecutive images, the matches of the pairs across it: against the model
          (rotation off by TURN_DEG or more, and the matches fit the model clearly worse than their own rotation), or for it
3 wrong   where most of them are against it (WRONG_SHARE); loose where nearly none hold the two parts together (LOOSE):
          there the model may be right, but only far images say so
A video that stands still, turns or walks is all the same to it. Parts that moved without turning are not seen.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import pair_verify, revisit
from .model import Model

NEAR = 8                 # images: at walking pace and 4-5 images/s about 2 s
TURN_DEG = 5.0
WORSE = 1.5              # times the epipolar error of the pair's own geometry
MAX_VOTE = 200           # matches: more from one pair do not count
WRONG_SHARE = 0.6
MIN_AGAINST = 40         # matches against the model that make a cut wrong
LOOSE = 30               # matches for the model; fewer = nothing holds the two parts together
MIN_SIDE = 5             # images on each side of a cut (the ends of a video are often weakly matched)
MIN_IMAGES = 20


def _against(A, B, xa: np.ndarray, xb: np.ndarray, focal: float, short: float) -> tuple[bool, float]:
    """Do the matches (normalized coordinates) of images A and B contradict their poses? And by how many degrees.
    short: cameras nearer than this stand on one spot."""
    E, mask = cv2.findEssentialMat(xa, xb, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=2.0 / focal)
    if E is None or E.shape != (3, 3):
        return False, 0.0
    Rm = B.R @ A.R.T
    R = cv2.recoverPose(E, xa, xb, np.eye(3), mask=mask)[1]
    deg = float(np.degrees(Rotation.from_matrix(R @ Rm.T).magnitude()))
    if deg <= TURN_DEG:
        return False, deg
    a, b = (np.column_stack([x, np.ones(len(x))]) for x in (xa, xb))
    model = revisit.epipolar_px(A, B, xa, xb, focal, short)
    if np.isfinite(model):
        lb, la = a @ E.T, b @ E
        own = np.abs((b * lb).sum(1)) / np.sqrt((lb[:, :2] ** 2).sum(1) + (la[:, :2] ** 2).sum(1) + 1e-18)
        return model > WORSE * float(np.median(own)) * focal, deg
    # the two cameras stand on one spot in the model: no epipolar lines, only the viewing rays can be compared
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b))
    off = np.degrees(np.arccos(np.clip(((a @ Rm.T) * b).sum(1), -1, 1)))
    return float(np.median(off)) > 2 * TURN_DEG, deg


def cuts(m: Model, pd: revisit.PairData) -> tuple[list[str], np.ndarray]:
    """Image names in video order and, for every place between two consecutive ones, [matches for the model, matches
    against it, median turn of the latter in degrees]."""
    ims = sorted((im for im in m.images.values() if pd.names.get(im.id) == im.name), key=lambda im: pd.order[im.id])
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    short = max(0.1 * float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))), 1e-9) if len(ims) > 1 else 0.0
    at = {im.id: k for k, im in enumerate(ims)}
    votes: list[list[tuple[int, bool, float]]] = [[] for _ in ims]
    for a, b, matches in pd.pairs.values():
        if a not in at or b not in at or abs(pd.order[a] - pd.order[b]) > NEAR:
            continue
        cam = m.cameras[m.images[a].camera_id]
        focal = float(pair_verify.camera_to_cv(cam)[0][0, 0])
        bad, deg = _against(m.images[a], m.images[b], pd.kp[a][matches[:, 0]], pd.kp[b][matches[:, 1]], focal, short)
        i, j = sorted((at[a], at[b]))
        for k in range(i, j):
            votes[k].append((min(len(matches), MAX_VOTE), bad, deg))
    out = np.zeros((max(len(ims) - 1, 0), 3))
    for k, v in enumerate(votes[:-1]):
        out[k] = (sum(n for n, bad, _ in v if not bad), sum(n for n, bad, _ in v if bad),
                  np.median([d for _, bad, d in v if bad] or [0]))
    return [im.name for im in ims], out


def judge(names: list[str], c: np.ndarray) -> dict:
    """{"wrong": [...], "loose": [...], "worst_share"}. A place = {"after", "before": the two images, "for", "against":
    matches, "turn_deg"}; of neighbouring cuts only the worst."""
    if len(names) < MIN_IMAGES:
        return {"skipped": f"{len(names)} images"}
    k = np.arange(len(c))
    inner = (k >= MIN_SIDE - 1) & (k < len(c) - MIN_SIDE + 1)
    share = c[:, 1] / np.maximum(c[:, 0] + c[:, 1], 1)
    wrong = inner & (share >= WRONG_SHARE) & (c[:, 1] >= MIN_AGAINST)
    loose = inner & (c[:, 0] < LOOSE) & ~wrong
    out: dict = {"worst_share": round(float(share[inner].max()), 2)}
    for key, on, order in (("wrong", wrong, -share), ("loose", loose, c[:, 0])):
        runs = np.split(np.flatnonzero(on), np.flatnonzero(np.diff(np.flatnonzero(on)) > NEAR) + 1) if on.any() else []
        out[key] = [{"after": names[i], "before": names[i + 1], "for": int(c[i, 0]), "against": int(c[i, 1]),
                     "turn_deg": round(float(c[i, 2]), 1)} for i in (int(r[np.argmin(order[r])]) for r in runs)]
    return out


def check(m: Model, db: Path) -> dict:
    """judge() of a registered model and the database it was mapped from."""
    if len(m.images) < MIN_IMAGES:
        return {"skipped": f"{len(m.images)} images"}
    pd = revisit.read_pairs(db, next(iter(m.cameras.values())), cameras=m.cameras)
    return judge(*cuts(m, pd))
