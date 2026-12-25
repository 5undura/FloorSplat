"""Link section registrations at the SfM level and bundle-adjust the whole building (stage `link`).

Generalized from experiments/final_v3/sfmjoint/sfm_link.py (5th scan, 5 sections, 7,192 images): with no manual
offsets it found every room placement, including a room the automatic placement had 90 deg wrong, and the result
beat the hand-tuned layout by +0.49 dB held-out PSNR (NIGHT_sfmjoint.md).

Input: per-section registrations (images + sparse/0, PINHOLE after undistortion) and a start placement per section
(merge's merged/layout.json; may be metres or tens of degrees off). Output: one COLMAP model in building coordinates
holding every image (`<section>__<name>`), and a refined section -> building similarity per section.

Steps (each leaves its result in the work folder; a rerun continues from the last finished step):
 1 contacts  where two sections meet: plan doors (if any) and places where their cameras come within
             contact_m of each other in the start placement. A section that touches nothing gets "broad" pairs
             (a thinned sample of all its images x a thinned sample of the placed sections).
 2 features  per section and camera: hard-linked image folder -> feature_extractor, DB camera fixed to the section
             model's camera (the section DB features are in distorted coordinates, so they cannot be reused).
 3 pairs     within a section: images sharing >= 30 points in the section model (top covis_k each) + time
             neighbours +-3 (natural name order). Between sections: images near each contact (trusted side
             door_radius, the side being placed room_radius, both thinned) all x all. matches_importer.
 3b lens     sections of one camera that found different focal lengths (more than focal_differ apart) are adjusted again, each
             by itself, with one common focal length (common_focal). A focal length that is 3% off changes a section's size
             and shape a little; bundle adjustment then pulled the joined sections 6 to 10% apart (experiments/link_size).
 4 init      sections in breadth-first order from the reference: fixed poses of the placed sections near the
             section's contacts -> point_triangulator. The section gets 3D points from its own poses too, and all
             matches between the two vote for one similarity (rigid_align, 12-23). Two places fit: these pairs are
             not used. Too few agree: image_registrator (3 rounds) -> sim3 from the registered images (rotation vote, then least squares with outliers
             removed). Still not good enough: one retry with broad pairs, else the start placement is kept ("weak").
 5 ba        every image at its placement -> point_triangulator -> bundle_adjuster (intrinsics fixed) ->
             point_triangulator (more points) -> bundle_adjuster. Two sections that share fewer than min_tracks 3D
             points are not tied: their matches are dropped first. A handful of look-alike points is enough to
             change the size of a whole section (experiments/link_trust).
 6 gauge     the final model is fitted back to the reference section's start placement with its images. Sections not
             tied to it, directly or through others, go back to their placement of step 4 as one piece. Then each
             section's final similarity is fitted from its images. Writes the building model and layout.json.

COLMAP options are those that ran on COLMAP 4.2.1 (Windows CUDA build, 2026-12) in the experiment. On that build
Ceres has no CUDA, so bundle_adjuster runs on the CPU (~2.5 h for 7,200 images); use_gpu has no effect there.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import math

import numpy as np

from .. import plyio
from . import database, rigid_align, runner
from . import model as cm
from .seam_register import RIGID_SPREAD, look_alike, rigid_refusal, set_camera, thin

SEP = "__"          # building image name = <section>__<section image name>
MIN_TRACK_OBS = 20  # an image counts as registered with at least this many triangulated observations


@dataclass
class LinkOpts:
    ref: str | None = None            # reference section (gauge); None = the one touching most others
    contact_m: float = 2.5            # sections touch where cameras come this close (start placement, horizontal)
    door_radius: float = 2.5          # trusted side: images within this of a contact
    room_radius: float = 4.5          # side being placed (start may be 2~3 m off): images within this
    max_cross_a: int = 150
    max_cross_b: int = 250
    covis_k: int = 12
    min_covis: int = 30
    time_neighbors: int = 3
    fixed_radius: float = 8.0         # init: placed-section images within this of the section's contacts
    max_image_size: int = 2000
    min_reg: int = 10
    broad_fallback: bool = True
    ba_gpu: bool = False              # BundleAdjustmentCeres.use_gpu (no effect without a CUDA Ceres)
    ba_backend: str = "ceres"         # "caspar": --BundleAdjustment.backend CASPAR (GPU), Ceres again if it fails
    feature_gpu: bool = True
    # initial alignment sanity (final_v3 run 1: room3 fitted on 24 images spread 0.14 m -> -46 deg, x0.61, passed)
    min_spread_m: float = 0.5         # registered images must spread at least this (largest std of centres)
    min_inlier_frac: float = 0.3
    scale_range: tuple = (0.8, 1.25)  # vs start placement
    # The start size is a guess (camera height, wall fit) and can be off by 1.6x. When most images agree on one rigid
    # placement, they are the better measurement (paper_e1 12-23: room3, 356 of 538 images within 4 cm, x0.93 of the
    # true size, was refused for being x0.577 of its start; every wrong fit in that run had under 30% agreeing)
    strong_frac: float = 0.5
    strong_inliers: int = 50
    strong_spread_m: float = 1.0
    strong_scale_range: tuple = (0.4, 2.5)
    min_tracks: int = 50              # two sections sharing fewer 3D points are not tied in the full BA (0 = tie all)
    common_focal: bool = True         # one focal length for sections of one camera (step 3b)
    keep_work: bool = False           # False: delete per-round alignment models and BA intermediates (46 GB on 5th)


@dataclass
class SectionInput:
    name: str
    data: Path                        # folder with images/ and sparse/0
    start: np.ndarray                 # 4x4 section -> building start placement
    model: cm.Model | None = field(default=None, repr=False)
    pinned: bool = False              # placed by hand (merged/layout.json source manual): kept at its start placement

    def load(self) -> "SectionInput":
        if self.model is None:
            self.model = cm.read_model(self.data / "sparse" / "0")
        return self


# ---------------------------------------------------------------- geometry helpers
def natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def poses(m: cm.Model, M: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (R cam_from_world, camera centre), in building coordinates if M (section -> building) is given."""
    out = {}
    if M is not None:
        s, R, t = plyio.similarity_parts(M)
    for im in m.images.values():
        Rc, tc = im.R, np.asarray(im.t, float)
        if M is not None:
            Rc = Rc @ R.T
            tc = s * tc - Rc @ t
        out[im.name] = (Rc, -Rc.T @ tc)
    return out


def _rot_err(Rall: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", Rall, R) - 1) / 2, -1, 1)))


def fit_sim3(Rs_src, C_src, Rs_dst, C_dst, rot_tol: float = 3.0, pos_tol: float = 0.15, iters: int = 3):
    """dst = s R src + t from per-image cam_from_world rotations and centres (same images in two frames).
    Rotation: vote (the image rotation agreeing with most others within rot_tol; images registered on a repeated
    door can be 90~180 deg off), chordal mean, then s, t by least squares; outliers (rotation or position) dropped
    and refitted. Returns (4x4, record)."""
    Rs_src, Rs_dst = np.asarray(Rs_src, float), np.asarray(Rs_dst, float)
    C_src, C_dst = np.asarray(C_src, float), np.asarray(C_dst, float)
    n = len(C_src)
    if n < 3:
        raise ValueError(f"fit_sim3: {n} images (need >= 3)")
    Rall = np.einsum("nji,njk->nik", Rs_dst, Rs_src)
    cand = np.arange(n) if n <= 400 else np.linspace(0, n - 1, 400).astype(int)
    cnt = [int((_rot_err(Rall, Rall[c]) < rot_tol).sum()) for c in cand]
    keep = _rot_err(Rall, Rall[cand[int(np.argmax(cnt))]]) < rot_tol
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    rerr = perr = np.zeros(n)
    for _ in range(iters + 2):
        U, _, Vt = np.linalg.svd(Rall[keep].sum(0))
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        a, b = C_src[keep] @ R.T, C_dst[keep]
        am, bm = a.mean(0), b.mean(0)
        s = float(((a - am) * (b - bm)).sum() / max(((a - am) ** 2).sum(), 1e-12))
        t = bm - s * am
        rerr = _rot_err(Rall, R)
        perr = np.linalg.norm(s * C_src @ R.T + t - C_dst, axis=1)
        new = (rerr < rot_tol) & (perr < pos_tol)
        if new.sum() < 6:
            break
        keep = new
    spread = float(np.linalg.norm(C_src[keep] - C_src[keep].mean(0), axis=1).max())
    if not (s > 0 and math.isfinite(s)) or spread < 1e-6:
        # cameras at one spot (turning in place) fix no scale (review 12-19: s blew up or came out negative)
        raise ValueError(f"fit_sim3: no usable scale (scale {s:.3g}, camera spread {spread:.2g})")
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, t
    return M, {"n": int(n), "inliers": int(keep.sum()), "rot_med_deg": round(float(np.median(rerr[keep])), 3),
               "pos_med_cm": round(100 * float(np.median(perr[keep])), 2),
               "spread_m": round(float(np.std(C_dst[keep], 0).max()), 3)}


def yaw_scale(M: np.ndarray) -> tuple[float, float, np.ndarray]:
    s, R, t = plyio.similarity_parts(M)
    return s, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t


def compare(M_new: np.ndarray, M_old: np.ndarray) -> dict:
    s1, y1, t1 = yaw_scale(M_new)
    s0, y0, t0 = yaw_scale(M_old)
    dy = (y1 - y0 + 180) % 360 - 180
    return {"scale": round(s1 / s0, 4), "yaw_deg": round(dy, 3), "dxy": [round(float(v), 3) for v in (t1 - t0)[:2]]}


def move_model(m: cm.Model, M: np.ndarray) -> None:
    """In place: section coordinates -> building coordinates (points X' = M X, poses R' = R R^T, t' = s t - R' t)."""
    s, R, t = plyio.similarity_parts(M)
    for im in m.images.values():
        Rn = im.R @ R.T
        im.q = plyio.mat_to_quat(Rn[None])[0]
        im.t = s * np.asarray(im.t, float) - Rn @ t
    for p in m.points.values():
        p.xyz = s * R @ np.asarray(p.xyz, float) + t


# ---------------------------------------------------------------- 1 contacts
def _clusters(P: np.ndarray, radius: float) -> list[np.ndarray]:
    """Group 2D points: cells of size radius, connected through the 8 neighbouring cells."""
    return [P[g] for g in _cluster_idx(P, radius)]


def _cluster_idx(P: np.ndarray, radius: float) -> list[np.ndarray]:
    """_clusters as row indices of P."""
    if not len(P):
        return []
    cell = np.floor(P / radius).astype(np.int64)
    members: dict[tuple[int, int], list[int]] = {}
    for i, c in enumerate(map(tuple, cell)):
        members.setdefault(c, []).append(i)
    seen, out = set(), []
    for c0 in members:
        if c0 in seen:
            continue
        grp, q = [], deque([c0])
        seen.add(c0)
        while q:
            c = q.popleft()
            grp += members[c]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in members and nb not in seen:
                        seen.add(nb)
                        q.append(nb)
        out.append(np.asarray(grp, np.int64))
    return out


MAX_DZ = 1.5        # cameras this much higher/lower are on another floor: not a contact (review 12-20)
CHUNK_PTS = 400     # medoid of at most this many cameras per chunk


def _medoid(P: np.ndarray) -> np.ndarray:
    """The point of P with the smallest summed distance to the others (a real camera position)."""
    Q = P if len(P) <= CHUNK_PTS else P[np.linspace(0, len(P) - 1, CHUNK_PTS).astype(int)]
    d = np.sqrt(((Q[:, None, :2] - Q[None, :, :2]) ** 2).sum(-1)).sum(1)
    return Q[int(np.argmin(d))]


def contact_chunks(G: np.ndarray, contact_m: float) -> list[tuple[np.ndarray, int]]:
    """[(contact point, cameras)] for one group of close cameras (N, 2 or 3). A group that fits in 2 x contact_m is one
    contact at its mean (as before). A longer one (review 12-20: an L-shaped or fully shared corridor: its mean lay
    where no camera was, so no cross pairs were made) is cut into 2 x contact_m cells along its principal axes, one
    contact per cell at the medoid of its cameras."""
    size = 2 * contact_m
    xy = G[:, :2]
    if float(np.ptp(xy, 0).max()) <= size:
        return [(G.mean(0), len(G))]
    c = xy.mean(0)
    _, _, Vt = np.linalg.svd(xy - c, full_matrices=False)
    uv = (xy - c) @ Vt.T
    cell = np.floor((uv - uv.min(0)) / size).astype(np.int64)
    keys = sorted({tuple(k) for k in cell})
    masks = [(cell == k).all(1) for k in keys]
    counts = np.array([int(m.sum()) for m in masks])
    big = counts >= max(3, 0.25 * counts.max())          # slivers at the ends / corners join the nearest chunk
    meds = [_medoid(G[m]) for m, b in zip(masks, big) if b]
    k = counts[big].copy()
    for m, b in zip(masks, big):
        if not b:
            c0 = G[m][:, :2].mean(0)
            k[int(np.argmin([np.hypot(*(q[:2] - c0)) for q in meds]))] += int(m.sum())
    return list(zip(meds, (int(x) for x in k)))


def _clusters_3(P: np.ndarray, radius: float, max_dz: float) -> list[np.ndarray]:
    """_clusters on x, y, each group split again into height bands (gaps over max_dz: floors)."""
    out = []
    for idx in _cluster_idx(P[:, :2], radius):
        H = P[idx]
        o = np.argsort(H[:, 2], kind="stable")
        cut = np.flatnonzero(np.diff(H[o, 2]) > max_dz) + 1
        out += [H[np.sort(part)] for part in np.split(o, cut)]
    return out


def find_contacts(cams: dict[str, np.ndarray], contact_m: float, doors: list | None = None,
                  max_pts: int = 4000, max_dz: float = MAX_DZ) -> list[dict]:
    """cams: section -> (N, 3) camera centres in the start placement. Contacts between each pair of sections:
    plan doors that both sections' cameras come near (within 2 x contact_m), and groups of places where their
    cameras come within contact_m. [{a, b, xy, kind, n}]
    doors: (x, y) (any pair of sections) or {"xy": (x, y), "sides": [[sections in one room], [in the other]]}: the
    door is used only for a pair with one section on each side (final_v3: plan rooms not where the sections are ->
    every pair got the same 4 corridor doors and room3 aligned -46 deg).
    Cameras count as close only within max_dz in height too (another floor is not a contact); camera contacts get
    "z" (their height) for near_images. A long group of close cameras gives several contacts (contact_chunks)."""
    names = list(cams)
    out = []
    sub = {}
    for n in names:
        C = np.asarray(cams[n], float)
        C = C[:, :3] if C.ndim == 2 and C.shape[1] >= 3 else np.c_[C.reshape(-1, 2), np.zeros(len(C))]
        sub[n] = C if len(C) <= max_pts else C[np.linspace(0, len(C) - 1, max_pts).astype(int)]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = sub[a], sub[b]
            if not len(A) or not len(B):
                continue
            got = []
            for d in doors or []:
                if isinstance(d, dict):
                    sa, sb = (set(x) for x in d["sides"])
                    if not ((a in sa and b in sb) or (a in sb and b in sa)):
                        continue
                    d = d["xy"]
                d = np.asarray(d, float)[:2]
                da = np.min(np.hypot(*(A[:, :2] - d).T))
                db_ = np.min(np.hypot(*(B[:, :2] - d).T))
                if da <= 2 * contact_m and db_ <= 2 * contact_m:
                    got.append({"a": a, "b": b, "xy": [round(float(d[0]), 3), round(float(d[1]), 3)], "kind": "door",
                                "n": 0})
            near = []
            for k in range(0, len(A), 512):          # A points within contact_m of any B camera (same floor)
                blk = A[k:k + 512]
                dd = np.sqrt(((blk[:, None, :2] - B[None, :, :2]) ** 2).sum(-1))
                dd[np.abs(blk[:, None, 2] - B[None, :, 2]) > max_dz] = np.inf
                near.append(blk[dd.min(1) <= contact_m])
            near = np.concatenate(near) if near else np.zeros((0, 3))
            if len(near):
                for G in _clusters_3(near, 2 * contact_m, max_dz):
                    prior = list(got)                 # chunks of one group are not merged with each other
                    for c, k in contact_chunks(G, contact_m):
                        if any(np.hypot(*(np.array(g["xy"]) - c[:2])) <= 2 * contact_m for g in prior):
                            continue                  # same place as a plan door (or an earlier chunk)
                        got.append({"a": a, "b": b, "xy": [round(float(c[0]), 3), round(float(c[1]), 3)],
                                    "z": round(float(c[2]), 3), "kind": "cameras", "n": int(k)})
            out += got
    return out


def link_order(names: list[str], contacts: list[dict], ref: str | None = None) -> tuple[str, list[str], list[str]]:
    """Reference (given, else the section with most contacts, ties -> first) and breadth-first order over the
    contact graph. Sections not reached are appended (they get broad pairs), again breadth first along their own contacts, so
    each comes after a section it touches. Returns (ref, order, unreached)."""
    deg = {n: 0 for n in names}
    adj = {n: set() for n in names}
    for c in contacts:
        deg[c["a"]] += 1
        deg[c["b"]] += 1
        adj[c["a"]].add(c["b"])
        adj[c["b"]].add(c["a"])
    if ref is None:
        ref = max(names, key=lambda n: (deg[n], -names.index(n)))
    elif ref not in names:
        raise ValueError(f"link.ref {ref!r} is not a section ({names})")
    order, seen, reached = [], set(), 0
    for first in [ref, *names]:
        if first in seen:
            continue
        seen.add(first)
        q = deque([first])
        while q:
            n = q.popleft()
            order.append(n)
            for m in sorted(adj[n], key=names.index):
                if m not in seen:
                    seen.add(m)
                    q.append(m)
        reached = reached or len(order)
    return ref, order, order[reached:]


# ---------------------------------------------------------------- 3 pairs
def covis_pairs(m: cm.Model, names: set[str] | None, k: int, min_shared: int) -> set[tuple[str, str]]:
    """Image pairs sharing >= min_shared 3D points in the model; for each image its top k partners.
    Shared counts come from the sparse point x image incidence A (1 where a point's track holds the image): C = A^T A,
    upper triangle (was O(track length^2) per point in Python)."""
    from scipy.sparse import coo_matrix, triu
    ims = [im for im in m.images.values() if names is None or im.name in names]
    nI = len(ims)
    tracks = [np.asarray(p.track) for p in m.points.values()]
    tracks = [t for t in tracks if len(t) >= 2]
    if not nI or not tracks:
        return set()
    lens = np.fromiter((len(t) for t in tracks), np.int64, len(tracks))
    img = np.concatenate([t[:, 0] for t in tracks]).astype(np.int64)
    row = np.repeat(np.arange(len(tracks), dtype=np.int64), lens)
    ids = np.array([im.id for im in ims], np.int64)
    o = np.argsort(ids, kind="stable")
    sid = ids[o]
    pos = np.clip(np.searchsorted(sid, img), 0, nI - 1)
    ok = sid[pos] == img
    A = coo_matrix((np.ones(int(ok.sum()), np.int64), (row[ok], o[pos[ok]])), shape=(len(tracks), nI)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1                                       # an image listed twice in one track counts once
    C = triu(A.T @ A, k=1).tocoo()
    c = np.asarray(C.data, np.int64)
    keep = c >= min_shared
    if not keep.any():
        return set()
    u = C.row[keep].astype(np.int64) * nI + C.col[keep].astype(np.int64)
    srt = np.argsort(u, kind="stable")
    u, c = u[srt], c[keep][srt]
    I, J = u // nI, u % nI
    out = set()
    for side_a, side_b in ((I, J), (J, I)):
        o = np.lexsort((-c, side_a))
        a_s, b_s = side_a[o], side_b[o]
        start = np.r_[0, np.flatnonzero(a_s[1:] != a_s[:-1]) + 1]
        for s0, s1 in zip(start, np.r_[start[1:], len(a_s)]):
            for j in range(s0, min(s1, s0 + k)):
                p, q = ims[int(a_s[j])].name, ims[int(b_s[j])].name
                out.add((p, q) if p < q else (q, p))
    return out


def time_pairs(names: list[str], neighbors: int) -> set[tuple[str, str]]:
    order = sorted(names, key=natural_key)
    out = set()
    for k in range(len(order)):
        for d in range(1, neighbors + 1):
            if k + d < len(order):
                p, q = order[k], order[k + d]
                out.add((p, q) if p < q else (q, p))
    return out


def near_images(P: dict[str, tuple[np.ndarray, np.ndarray]], xy, radius: float | None, max_n: int,
                z: float | None = None, max_dz: float = MAX_DZ) -> list[str]:
    """Images whose centre is within radius (None = all) of xy (and within max_dz of height z when given: same
    floor), thinned to max_n (one per 0.25 m x 8 headings)."""
    names = [n for n in P if (radius is None or np.hypot(P[n][1][0] - xy[0], P[n][1][1] - xy[1]) <= radius)
             and (z is None or abs(float(P[n][1][2]) - z) <= max_dz)]
    if not names:
        return []
    C = np.array([P[n][1] for n in names])
    F = np.array([P[n][0].T @ np.array([0, 0, 1.0]) for n in names])
    d = np.zeros(len(names)) if xy is None else np.hypot(C[:, 0] - xy[0], C[:, 1] - xy[1])
    return [names[i] for i in thin(C, F, d, np.arange(len(names)), max_n)]


def bname(sec: str, name: str) -> str:
    return f"{sec}{SEP}{name}"


def split_bname(n: str) -> tuple[str, str]:
    s, rest = n.split(SEP, 1)
    return s, rest


# ---------------------------------------------------------------- runner
class Colmap:
    def __init__(self, exe: str, log_file: Path, log: Callable[[str], None]):
        self.exe, self.log_file, self.log = exe, log_file, log

    def __call__(self, *args) -> None:
        cmd = [self.exe, *[str(a) for a in args]]
        self.log(f"colmap {args[0]}")
        r = runner.run(cmd, log_file=self.log_file)
        if getattr(r, "cancelled", False):
            raise runner.Cancelled(f"colmap {args[0]} cancelled")
        if not r.ok:
            raise RuntimeError(f"colmap {args[0]} failed (code {r.code}): {' / '.join(r.tail[-3:])}")

    def analyzer_reproj(self, path: Path) -> float | None:
        """Mean reprojection error (px) from model_analyzer; None if it failed or printed no finite number."""
        r = runner.run([self.exe, "model_analyzer", "--path", str(path)], log_file=self.log_file)
        if getattr(r, "cancelled", False):
            raise runner.Cancelled("colmap model_analyzer cancelled")
        m = re.search(r"Mean reprojection error:\s*(\S+?)(?:px)?\s*$", r.text, re.M) if r.ok else None
        try:
            v = float(m.group(1)) if m else None
        except ValueError:
            return None
        if v is not None and np.isfinite(v) and v >= cm.BEHIND:      # a point behind its camera: the mean of the others
            v = cm.read_model(path).mean_reproj_error()
        return v if v is not None and np.isfinite(v) else None


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# COLMAP 4.1+ (colmap.github.io/faq.html "Use the Caspar GPU bundle adjustment backend"): CERES (default) | CASPAR.
# 4.2.1 option_manager.cc AddBundleAdjustmentOptions: enum CERES, CASPAR (upper case). A build without Caspar
# accepts the option and then aborts (LOG(FATAL_THROW)) -> non-zero exit -> Ceres fallback. not verified on Windows yet (exit code)
OPT_BA_BACKEND = "--BundleAdjustment.backend"
CASPAR_CAMERAS = {"PINHOLE", "SIMPLE_RADIAL"}    # caspar_model_adapter.h (4.2.1); others are skipped silently
TRI_ARGS = ["--refine_intrinsics", "0", "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0",
            "--Mapper.ba_refine_principal_point", "0"]


def _registered(im: cm.Image) -> bool:
    pid = np.asarray(im.pid)
    return bool(len(pid)) and int((pid >= 0).sum()) >= MIN_TRACK_OBS


# ---------------------------------------------------------------- main
FOCAL_DIFFER = 0.01  # step 3b: nothing to do while the focal lengths are this close (flat sections: 0.9% apart at most)
FOCAL_SAME = 0.04    # further than this from the middle one: taken for another camera or zoom, left alone
SIZE_SAME = 0.05     # undistorted photos of one camera differ this little in width and height


def _focal(c: cm.Camera) -> float:
    return float(np.sqrt(c.params[0] * c.params[1 if len(c.params) == 4 else 0]))


def focal_groups(models: dict[str, cm.Model]) -> dict[str, float]:
    """section -> common focal length (geometric mean of fx and fy), for sections that look like one camera but found focal
    lengths more than FOCAL_DIFFER apart. Only sections with one pinhole camera."""
    info = {}
    for n, m in models.items():
        cams = list(m.cameras.values())
        if len(cams) == 1 and cm.CAM_NAMES.get(cams[0].model) in ("PINHOLE", "SIMPLE_PINHOLE"):
            c = cams[0]
            info[n] = (_focal(c), c.width, c.height)
    out: dict[str, float] = {}
    left = list(info)
    while left:
        w, h = info[left[0]][1:]
        size = [n for n in left if max(abs(info[n][1] / w - 1), abs(info[n][2] / h - 1)) <= SIZE_SAME]
        left = [n for n in left if n not in size]
        mid = float(np.median([info[n][0] for n in size]))
        same = [n for n in size if abs(np.log(info[n][0] / mid)) <= FOCAL_SAME]
        f = [info[n][0] for n in same]
        if len(same) > 1 and np.log(max(f) / min(f)) > FOCAL_DIFFER:
            out.update({n: float(np.median(f)) for n in same})
    return out


def with_focal(m: cm.Model, focal: float) -> dict[int, cm.Camera]:
    """The section's cameras with this focal length; the ratio of fx and fy stays."""
    out = {}
    for k, c in m.cameras.items():
        q = np.array(c.params, float)
        nf = 2 if len(q) == 4 else 1
        q[:nf] *= focal / _focal(c)
        out[k] = cm.Camera(k, c.model, c.width, c.height, q)
    return out


def link(sections: list[SectionInput], work: Path, exe: str, opts: LinkOpts,
         doors: list[tuple[float, float]] | None = None, log: Callable[[str], None] = print) -> dict:
    """Run steps 1~6 in work (resumable). Returns the report; the building model is work/building/sparse/0 and the
    report (with per-section matrices) work/link.json."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    col = Colmap(exe, work / "colmap.log", log)
    S = {s.name: s.load() for s in sections}
    names = list(S)
    start = {n: np.asarray(S[n].start, float) for n in names}
    P0 = {n: poses(S[n].model, start[n]) for n in names}

    # 1 contacts
    cp = work / "contacts.json"
    if cp.exists():
        C = json.loads(cp.read_text(encoding="utf-8"))
    else:
        cams = {n: np.array([c for _, c in P0[n].values()]) for n in names}
        contacts = find_contacts(cams, opts.contact_m, doors)
        ref, order, unreached = link_order(names, contacts, opts.ref)
        C = {"ref": ref, "order": order, "unreached": unreached, "contacts": contacts}
        cp.write_text(json.dumps(C, indent=1), encoding="utf-8")
    ref, order = C["ref"], C["order"]
    log(f"link: reference {ref}, order {order}, {len(C['contacts'])} contacts"
        + (f", no contact (broad pairs): {C['unreached']}" if C["unreached"] else ""))

    # 2 features
    db = work / "db.db"
    img_all = work / "img_all"
    if not (work / "features.done").exists():
        if db.exists():
            db.unlink()
        for n in names:
            m = S[n].model
            groups: dict[int, list[str]] = {}
            for im in m.images.values():
                groups.setdefault(im.camera_id, []).append(im.name)
            for cid, ims in groups.items():
                g = work / "img" / f"{n}_cam{cid}"
                for nm in ims:
                    _link(S[n].data / "images" / nm, g / bname(n, nm))
                    _link(S[n].data / "images" / nm, img_all / bname(n, nm))
                before = {v[1] for v in database.read_images(db).values()} if db.exists() else set()
                cam = m.cameras[cid]
                col("feature_extractor", "--database_path", db, "--image_path", g, "--ImageReader.single_camera", "1",
                    "--ImageReader.camera_model", cm.CAM_NAMES[cam.model],
                    "--FeatureExtraction.max_image_size", opts.max_image_size,
                    "--FeatureExtraction.use_gpu", "1" if opts.feature_gpu else "0")
                ids = database.read_images(db)
                new = {ids[bname(n, nm)][1] for nm in ims if bname(n, nm) in ids} - before
                if len(new) != 1:
                    raise RuntimeError(f"{n} camera {cid}: expected one new DB camera, got {sorted(new)}")
                set_camera(db, new.pop(), cam)
                log(f"features {n} camera {cid}: {len(ims)} images")
        (work / "features.done").write_text("ok")
    ids = database.read_images(db)

    def match(pairs: set[tuple[str, str]], tag: str) -> None:
        f = work / f"pairs_{tag}.txt"
        f.write_text("".join(f"{p} {q}\n" for p, q in sorted(pairs)), encoding="utf-8")
        col("matches_importer", "--database_path", db, "--match_list_path", f, "--match_type", "pairs",
            "--FeatureMatching.use_gpu", "1" if opts.feature_gpu else "0")

    # 3 pairs
    placed_before = {n: order[:i] for i, n in enumerate(order)}
    if not (work / "matches.done").exists():
        pairs: set[tuple[str, str]] = set()
        stat = {"within": {}, "cross": []}
        for n in names:
            m = S[n].model
            within = covis_pairs(m, None, opts.covis_k, opts.min_covis) | time_pairs(
                [im.name for im in m.images.values()], opts.time_neighbors)
            pairs |= {(bname(n, p), bname(n, q)) for p, q in within}
            stat["within"][n] = len(within)
        for c in C["contacts"]:
            a, b = c["a"], c["b"]
            # trusted side = placed earlier in the order
            ta, tb = (a, b) if order.index(a) < order.index(b) else (b, a)
            A = near_images(P0[ta], c["xy"], opts.door_radius, opts.max_cross_a, z=c.get("z"))
            B = near_images(P0[tb], c["xy"], opts.room_radius, opts.max_cross_b, z=c.get("z"))
            pairs |= {tuple(sorted((bname(ta, x), bname(tb, y)))) for x in A for y in B}
            stat["cross"].append({**c, "trusted": ta, "images_a": len(A), "images_b": len(B)})
        for n in C["unreached"]:
            pairs |= broad_pairs(n, placed_before[n] or [x for x in names if x != n], P0, opts)
        stat["total"] = len(pairs)
        (work / "pairs_stat.json").write_text(json.dumps(stat, indent=1), encoding="utf-8")
        log(f"pairs: {len(pairs):,} (within {stat['within']}, cross {len(stat['cross'])} contacts)")
        match(pairs, "main")
        (work / "matches.done").write_text("ok")

    def write_init(path: Path, mats: dict[str, np.ndarray], include: Callable[[str, str], bool]) -> int:
        cams, imgs = {}, {}
        for n, M in mats.items():
            m = S[n].model
            sc, R, t = plyio.similarity_parts(M)
            for im in m.images.values():
                key = bname(n, im.name)
                if key not in ids or not include(n, im.name):
                    continue
                iid, cid = ids[key]
                if cid not in cams:
                    c = m.cameras[im.camera_id]
                    cams[cid] = cm.Camera(cid, c.model, c.width, c.height, np.asarray(c.params, float))
                Rc = im.R @ R.T
                imgs[iid] = cm.Image(iid, plyio.mat_to_quat(Rc[None])[0], sc * np.asarray(im.t, float) - Rc @ t, cid, key)
        path.mkdir(parents=True, exist_ok=True)
        cm.write_model(cm.Model(cams, imgs, {}), path)
        return len(imgs)

    # 3b one focal length for sections of one camera
    fp = work / "focal.json"
    if fp.exists():
        FR = json.loads(fp.read_text(encoding="utf-8"))
    else:
        FR = {n: {"focal": f} for n, f in (focal_groups({n: S[n].model for n in names}) if opts.common_focal else {}).items()
              if not S[n].pinned}
        fp.write_text(json.dumps(FR, indent=1), encoding="utf-8")
    for n, r in FR.items():
        w = work / "focal" / n
        old = S[n].model
        if not (w / "adjusted" / "images.bin").exists():
            shutil.rmtree(w, ignore_errors=True)
            S[n].model = cm.Model(with_focal(old, r["focal"]), old.images, old.points)
            write_init(w / "0", {n: np.eye(4)}, lambda s, nm: True)
            src = "0"
            for k in range(1, 4):
                dst = "part" if k == 3 else f"ba{k}"
                for d in (f"tri{k}", dst):
                    (w / d).mkdir(parents=True)
                col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", w / src,
                    "--output_path", w / f"tri{k}", "--clear_points", "1", *TRI_ARGS)
                col("bundle_adjuster", "--input_path", w / f"tri{k}", "--output_path", w / dst,
                    "--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
                    "--BundleAdjustment.refine_extra_params", "0", *runner.BA_STOP)
                src = dst
            (w / "part").rename(w / "adjusted")
            for d in ("0", "tri1", "ba1", "tri2", "ba2", "tri3"):
                shutil.rmtree(w / d, ignore_errors=True)
        S[n].model = adjusted_section(old, cm.read_images(w / "adjusted"), n, r["focal"])
        P0[n] = poses(S[n].model, start[n])
        r["found"] = round(_focal(next(iter(old.cameras.values()))), 2)
    if FR:
        fp.write_text(json.dumps(FR, indent=1), encoding="utf-8")
        log("link: one focal length for sections of one camera: "
            + ", ".join(f"{n} {r['found']:.0f} -> {r['focal']:.0f}" for n, r in FR.items()))

    # 4 init alignment
    ip = work / "init_align.json"
    IA = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else {}
    cur = {ref: start[ref]}
    for n in order[1:]:
        if n in IA:
            cur[n] = np.array(IA[n]["M"])
            continue
        if S[n].pinned:         # placed by hand (review 12-20): kept where the user put it, a reference for others
            rec = {"M": start[n].tolist(), "pinned": True, "vs_start": compare(start[n], start[n]),
                   "contacts": sum(1 for c in C["contacts"] if n in (c["a"], c["b"]))}
            log(f"{n} init: placed by hand (pinned), kept at its start placement")
        else:
            rec = _align_one(n, order, cur, C, S, P0, start, opts, work, col, write_init, match, log)
        IA[n] = rec
        cur[n] = np.array(rec["M"])
        ip.write_text(json.dumps(IA, indent=1), encoding="utf-8")
    # a section that found nothing to attach to among the sections before it tries once more against the ones
    # placed after it (its contacts there were matched in step 3)
    for n in order[1:]:
        r = IA[n]
        if not r.get("weak") or r.get("retried") or S[n].pinned:
            continue
        others = [x for x in order if x != n and x in cur and not IA.get(x, {}).get("weak")]
        later = {x for x in others if order.index(x) > order.index(n)}
        if not any({c["a"], c["b"]} & later and n in (c["a"], c["b"]) for c in C["contacts"]):
            continue
        rec = _align_one(n, order, cur, C, S, P0, start, opts, work, col, write_init, match, log,
                         placed=others, retry=True)
        if rec.get("weak"):
            IA[n]["retried"] = True
        else:
            IA[n] = {**rec, "retried": True}
            cur[n] = np.array(rec["M"])
            log(f"{n}: attached on retry against the sections placed after it")
        ip.write_text(json.dumps(IA, indent=1), encoding="utf-8")

    # 5 full BA
    ba_args = ["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
               "--BundleAdjustment.refine_extra_params", "0"] + (
        ["--BundleAdjustmentCeres.use_gpu", "1"] if opts.ba_gpu else [])
    used: list[str] = []

    def caspar_skip_reason(src: Path) -> str | None:
        """Caspar (COLMAP 4.2.1) optimizes only PINHOLE / SIMPLE_RADIAL cameras and silently skips the others with exit
        0 (an imported SIMPLE_PINHOLE section would just keep its start poses), so check before asking for it."""
        models = {cm.CAM_NAMES.get(c.model, str(c.model)) for c in cm.read_cameras(src).values()}
        bad = sorted(models - CASPAR_CAMERAS)
        return f"camera model {', '.join(bad)} (Caspar takes {', '.join(sorted(CASPAR_CAMERAS))} only)" if bad else None

    F = work / "full"
    tp = work / "ties.json"
    progress = F / "ba_progress.json"      # backends used so far in an unfinished full BA (resume keeps "Ceres for the rest")

    def poses_moved(a: Path, b: Path) -> bool:
        A, B = cm.read_images(a), cm.read_images(b)
        return any(i in B and (np.abs(A[i].q - B[i].q).max() > 1e-9 or np.abs(A[i].t - B[i].t).max() > 1e-9)
                   for i in A)

    def triangulate_init() -> None:
        shutil.rmtree(F / "tri1", ignore_errors=True)
        (F / "tri1").mkdir(parents=True)
        col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", F / "init",
            "--output_path", F / "tri1", "--clear_points", "1", *TRI_ARGS)

    def bundle_adjust(src: Path, dst: Path) -> None:
        """Caspar (COLMAP 4.1+, GPU, only in builds made with CASPAR_ENABLED; the official 4.2.1 Windows zip has
        it off) fits this step when the cameras are PINHOLE (the undistorted section models): intrinsics fixed
        (refine_focal = refine_extra, as Caspar needs), no pose priors. Caspar writes to `<dst>_caspar` and the
        result moves to `dst` only when it is checked: the reprojection error of input and output can both be read,
        the output is no worse than 1.05x the input, and the poses moved (a silent skip leaves them as they were).
        Otherwise the same step runs on Ceres, and Ceres for the rest (also after a resume)."""
        if opts.ba_backend == "caspar" and "ceres" not in used:
            why = caspar_skip_reason(src)
            if why is None:
                tmp = dst.with_name(dst.name + "_caspar")
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                try:
                    col("bundle_adjuster", "--input_path", src, "--output_path", tmp, *ba_args,
                        OPT_BA_BACKEND, "CASPAR")
                    before, after = col.analyzer_reproj(src), col.analyzer_reproj(tmp)
                    if before is None or after is None:
                        why = f"reprojection error could not be read ({before} -> {after})"
                    elif after > before * 1.05:
                        why = f"reprojection error {before} -> {after} px"
                    elif not poses_moved(src, tmp):
                        why = "no pose changed (Caspar skipped the model)"
                    else:
                        shutil.rmtree(dst, ignore_errors=True)
                        tmp.rename(dst)
                        used.append("caspar")
                        progress.write_text(json.dumps(used), encoding="utf-8")
                        return
                except RuntimeError as e:
                    why = str(e)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            log(f"link: Caspar bundle adjustment not used ({why}); running it on Ceres")
        col("bundle_adjuster", "--input_path", src, "--output_path", dst, *ba_args, *runner.BA_STOP)
        used.append("ceres")
        progress.write_text(json.dumps(used), encoding="utf-8")

    if not (F / "ba2" / "images.bin").exists():
        if progress.exists() and "ceres" in json.loads(progress.read_text(encoding="utf-8")):
            used.append("ceres")           # an earlier try fell back to Ceres: do not ask for Caspar again
        write_init(F / "init", cur, lambda s, nm: True)
        for d in ("ba1", "tri2", "ba2"):
            (F / d).mkdir(parents=True, exist_ok=True)
        triangulate_init()
        if not tp.exists():
            shared = shared_tracks(cm.read_model(F / "tri1"))
            tied = [[a, b] for (a, b), k in sorted(shared.items()) if k >= opts.min_tracks]
            tp.write_text(json.dumps({"shared": [[a, b, k] for (a, b), k in sorted(shared.items())], "tied": tied}),
                          encoding="utf-8")
        T = json.loads(tp.read_text(encoding="utf-8"))
        loose = [f"{a}-{b} ({k})" for a, b, k in T["shared"] if [a, b] not in T["tied"]]
        if opts.min_tracks > 0 and drop_matches(db, {tuple(x) for x in T["tied"]}) and loose:
            log(f"link: sections sharing fewer than {opts.min_tracks} points are not tied: {', '.join(loose)}")
            triangulate_init()
        bundle_adjust(F / "tri1", F / "ba1")
        col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", F / "ba1",
            "--output_path", F / "tri2", "--clear_points", "0", *TRI_ARGS)
        bundle_adjust(F / "tri2", F / "ba2")
        used = used[-2:]                   # this run's two steps
        (F / "ba_backend.json").write_text(json.dumps(used), encoding="utf-8")
        progress.unlink(missing_ok=True)
        if not opts.keep_work:
            for d in ("init", "tri1", "ba1", "tri2"):
                shutil.rmtree(F / d, ignore_errors=True)

    # 6 gauge + report
    J = cm.read_model(F / "ba2")
    ties = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None    # none: BA of an older version
    rep = gauge_and_report(J, S, start, ref, IA, C, cur, ties["tied"] if ties and opts.min_tracks > 0 else None)
    if FR:
        rep["focal"] = FR
    if ties:
        rep["shared_points"] = ties["shared"]
    if not used and (F / "ba_backend.json").exists():   # BA result reused from an earlier run
        used = json.loads((F / "ba_backend.json").read_text(encoding="utf-8"))
    if used:
        rep["ba_backend"] = used
    out_model = work / "building" / "sparse" / "0"
    if out_model.exists():
        shutil.rmtree(out_model)
    cm.write_model(J, out_model)          # J moved into the gauge in place
    try:
        rep["reproj_px"] = {"building": col.analyzer_reproj(F / "ba2"),
                            **{n: col.analyzer_reproj(S[n].data / "sparse" / "0") for n in names}}
    except Exception as e:  # noqa: BLE001  (report only)
        rep["reproj_px"] = {"error": str(e)}
    (work / "link.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    px = ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v or 'not read'}" for k, v in rep["reproj_px"].items())
    log(f"link done: {len(J.images):,} images, {len(J.points):,} points, reprojection error (px): {px}")
    return rep


def adjusted_section(old: cm.Model, got: dict[int, cm.Image], n: str, focal: float) -> cm.Model:
    """The section with the poses of got (images <n>__<name>), moved back onto its own old poses as one piece, so placements and
    results made in its old coordinates still fit. Images got does not have keep their pose."""
    new = {split_bname(im.name)[1]: im for im in got.values()}
    ims = {k: cm.Image(im.id, im.q, im.t, im.camera_id, im.name, im.xy, im.pid) for k, im in old.images.items()}
    both = [im for im in ims.values() if im.name in new]
    size = float(np.linalg.norm(np.ptp([im.center for im in both], axis=0)))
    M, _ = fit_sim3([new[im.name].R for im in both], [new[im.name].center for im in both], [im.R for im in both],
                    [im.center for im in both], pos_tol=0.1 * size)
    back = poses(cm.Model({}, {i: new[im.name] for i, im in enumerate(both)}, {}), M)
    for im in both:
        R, C = back[bname(n, im.name)]
        im.q, im.t = plyio.mat_to_quat(R[None])[0], -R @ C
    return cm.Model(with_focal(old, focal), ims, old.points)


def shared_tracks(J: cm.Model) -> dict[tuple[str, str], int]:
    """(section, section) -> 3D points seen by images of both."""
    sec_of = {im.id: split_bname(im.name)[0] for im in J.images.values()}
    out: dict[tuple[str, str], int] = {}
    for p in J.points.values():
        ss = sorted({sec_of[int(i)] for i in np.asarray(p.track)[:, 0]})
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                out[a, b] = out.get((a, b), 0) + 1
    return out


def drop_matches(db: Path, tied: set[tuple[str, str]]) -> int:
    """Removes from the DB every match between two sections that are not tied. -> image pairs removed."""
    mx = rigid_align.MAX_ID
    with closing(sqlite3.connect(str(db))) as c:
        sec_of = {i: split_bname(n)[0] for i, n in c.execute("SELECT image_id, name FROM images")}
        gone = 0
        for t in ("two_view_geometries", "matches"):
            try:
                ids = [p for (p,) in c.execute(f"SELECT pair_id FROM {t}")]
            except sqlite3.OperationalError:                  # no matching was run
                continue
            bad = []
            for p in ids:
                a, b = sorted((sec_of[(p - p % mx) // mx], sec_of[p % mx]))
                if a != b and (a, b) not in tied:
                    bad.append((p,))
            c.executemany(f"DELETE FROM {t} WHERE pair_id = ?", bad)
            gone = max(gone, len(bad))
        c.commit()
    return gone


def groups(names: list[str], tied: list) -> list[set[str]]:
    """Sections joined by ties, directly or through others."""
    out = [{n} for n in names]
    for a, b in tied:
        ga, gb = next(g for g in out if a in g), next(g for g in out if b in g)
        if ga is not gb:
            ga |= gb
            out.remove(gb)
    return out


def move_group(J: cm.Model, S: dict, group: set[str], place: dict) -> None:
    """In place: the images and points of these sections back to their placements, as one piece."""
    ims = [im for im in J.images.values() if split_bname(im.name)[0] in group]
    P = {n: poses(S[n].model, place[n]) for n in group}
    to = [P[n][nm] for n, nm in (split_bname(im.name) for im in ims)]
    try:
        M, _ = fit_sim3([im.R for im in ims], [im.center for im in ims], [r for r, _ in to], [c for _, c in to],
                        rot_tol=5.0, pos_tol=0.5)
    except ValueError:                                        # a few cameras on one spot: nothing to fit
        return
    ids = {im.id for im in ims}
    pts = {k: p for k, p in J.points.items() if int(np.asarray(p.track)[0, 0]) in ids}
    move_model(cm.Model({}, {im.id: im for im in ims}, pts), M)


def bend(own: dict, J_poses: dict, M: np.ndarray) -> dict:
    """How far a section's images are from being its own registration moved as one piece: 90th percentile of the
    distances, in m and as a share of the section's size (farthest camera from the middle)."""
    s, R, t = plyio.similarity_parts(M)
    A = np.array([s * R @ own[k][1] + t for k in J_poses])
    B = np.array([c for _, c in J_poses.values()])
    size = float(np.linalg.norm(A - A.mean(0), axis=1).max())
    p90 = float(np.percentile(np.linalg.norm(A - B, axis=1), 90))
    return {"p90_m": round(p90, 3), "of_size": round(p90 / max(size, 1e-9), 4)}


def broad_pairs(n: str, others: list[str], P0, opts: LinkOpts) -> set[tuple[str, str]]:
    B = near_images(P0[n], None, None, opts.max_cross_b)
    out = set()
    for o in others:
        A = near_images(P0[o], None, None, max(10, opts.max_cross_a // max(1, len(others))))
        out |= {tuple(sorted((bname(o, x), bname(n, y)))) for x in A for y in B}
    return out


def judge_fit(f: dict | None, M: np.ndarray | None, start: np.ndarray, opts: LinkOpts) -> str | None:
    """None = acceptable initial alignment, else the reason it is rejected."""
    if f is None or M is None:
        return "no fit"
    if f["inliers"] < opts.min_reg:
        return f"{f['inliers']} inliers < {opts.min_reg}"
    if f["inliers"] < opts.min_inlier_frac * f["n"]:
        return f"inliers {f['inliers']}/{f['n']} < {opts.min_inlier_frac:.0%}"
    if f["spread_m"] < opts.min_spread_m:
        return f"registered images spread {f['spread_m']} m < {opts.min_spread_m} m (a few images on one spot)"
    sc = compare(M, start)["scale"]
    strong = (f["inliers"] >= max(opts.strong_inliers, opts.strong_frac * f["n"])
              and f["spread_m"] >= opts.strong_spread_m)
    lo, hi = opts.strong_scale_range if strong else opts.scale_range
    if not lo <= sc <= hi:
        return f"scale x{sc} vs start outside {lo}~{hi}"
    return None


def with_mate(n: str, contacts: list[dict], unreached: list[str], cur: dict, start: dict) -> np.ndarray:
    """Placement of a section the images attach to nothing: its start. But when merge only put it beside the others together
    with a section it touches ("beside_group") and link moved that one, it goes along, so the two stay joined."""
    mate = next((x for c in contacts for x in (c["a"], c["b"]) if x != n and x in unreached and x in cur), None) \
        if n in unreached else None
    return start[n] if mate is None else cur[mate] @ np.linalg.inv(start[mate]) @ start[n]


def _align_one(n, order, cur, C, S, P0, start, opts, work, col, write_init, match, log,
               placed: list[str] | None = None, retry: bool = False) -> dict:
    """Initial alignment of section n to the placed sections. Tries, in order, until one passes judge_fit:
    all contacts -> camera contacts only (if plan doors were among them) -> broad pairs. Else start ("weak").
    placed: reference sections (default: those before n in order); retry: contacts only, work dirs retry_*."""
    db, img_all = work / "db.db", work / "img_all"
    if placed is None:
        placed = [x for x in order[:order.index(n)] if x in cur]
    mine = [c for c in C["contacts"] if n in (c["a"], c["b"]) and (c["b"] if c["a"] == n else c["a"]) in placed]
    rec: dict = {"contacts": len(mine), "attempts": []}
    own = poses(S[n].model)
    rigid_log: list[dict] = rec.setdefault("rigid", [])

    def rigid(w: Path) -> tuple[np.ndarray | None, dict]:
        """Section n as one rigid piece against w/tri0: (section -> building or None, record in the form of fit_sim3)."""
        A = cm.read_model(w / "tri0")
        near_a = {i for i, im in A.images.items() if len(im.pid) and (im.pid >= 0).any()}
        mine_ids = {i for nm, (i, _) in database.read_images(db).items() if nm.startswith(n + SEP)}
        use = rigid_align.linked_images(db, near_a, mine_ids)      # only these can vote: no need for the whole section
        rec = {"reason": "no verified matches with the placed sections"}
        M = None
        if len(use) == 1:                   # one stray image cannot vote, and COLMAP stops with an error below two
            rec = {"reason": "only one image has verified matches with the placed sections"}
        elif use:
            write_init(w / "init_own", {n: np.eye(4)}, lambda s, nm: bname(s, nm) in use)
            (w / "tri_own").mkdir(parents=True, exist_ok=True)
            col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", w / "init_own",
                "--output_path", w / "tri_own", "--clear_points", "1", *TRI_ARGS)
            B = cm.read_model(w / "tri_own")
            C = np.array([im.center for im in B.images.values()])
            M, rec = rigid_align.align(rigid_align.correspondences(db, A, B), C)
        why = rec.get("reason") or rigid_refusal(rec)
        if M is not None and not why:
            sc = compare(M, start[n])["scale"]
            lo, hi = opts.strong_scale_range
            if not lo <= sc <= hi:
                why = f"scale x{sc} vs start outside {lo}~{hi}"
            elif rec["spread_m"] < RIGID_SPREAD:
                why = f"matched points spread {rec['spread_m']} m < {RIGID_SPREAD} m"
        two = M is not None and look_alike(rec)
        rigid_log.append({**rec, **({"rejected": why} if why else {}), **({"look_alike": True} if two else {})})
        if two:
            log(f"{n}: not attached from these images ({why})")
            return None, rigid_log[-1]
        if why:
            log(f"{n}: rigid alignment not used ({why}); registering its images one by one")
            return None, rec
        return M, {**rec, "method": "rigid", "n": rec["images_b"], "inliers": rec["images_b"]}

    def attempt(tag: str, contacts: list[dict] | None) -> tuple[np.ndarray | None, dict | None, int]:
        w = work / f"{'retry_' if retry else ''}align_{n}_{tag}"
        if contacts:
            pts = np.array([c["xy"] for c in contacts])
            zs = np.array([c.get("z", np.nan) for c in contacts], float)
            placed_poses = {s: poses(S[s].model, cur[s]) for s in placed}      # once, not per image

            def near(s, nm):
                Cc = placed_poses[s].get(nm)
                if Cc is None:
                    return False
                ok = np.hypot(*(pts - Cc[1][:2]).T) <= opts.fixed_radius
                ok &= np.isnan(zs) | (np.abs(zs - Cc[1][2]) <= MAX_DZ)          # same floor as the contact
                return bool(ok.any())
        else:
            def near(s, nm):
                return True
        if write_init(w / "init", {s: cur[s] for s in placed}, near) < 2:
            rigid_log.append({"rejected": "fewer than 2 placed images near the contacts"})
            return None, None, 0
        (w / "tri0").mkdir(parents=True, exist_ok=True)
        col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", w / "init",
            "--output_path", w / "tri0", "--clear_points", "1", *TRI_ARGS)
        M, f = rigid(w)
        if M is not None:
            if not opts.keep_work:
                shutil.rmtree(w, ignore_errors=True)
            return M, f, f["inliers"]
        if f.get("look_alike"):     # one by one, half the images went to each place and their mean was taken (12-23: 0.5 m off)
            if not opts.keep_work:
                shutil.rmtree(w, ignore_errors=True)
            return None, None, 0
        src, best, best_dir = w / "tri0", 0, None
        for k in range(1, 4):
            rd = w / f"reg{k}"
            rd.mkdir(exist_ok=True)
            try:
                col("image_registrator", "--database_path", db, "--input_path", src, "--output_path", rd,
                    "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
            except RuntimeError as e:
                log(f"{n}: image_registrator round {k} failed ({e})")
                break
            got = sum(1 for im in cm.read_images(rd).values()
                      if im.name.startswith(n + SEP) and _registered(im))
            log(f"{n} ({tag}) register round {k}: {got} images")
            if got <= best:
                break
            best, best_dir = got, rd
            if k == 3:                  # last round: its triangulation would never be read (~10 min per section)
                break
            td = w / f"tri{k}"
            td.mkdir(exist_ok=True)
            col("point_triangulator", "--database_path", db, "--image_path", img_all, "--input_path", rd,
                "--output_path", td, "--clear_points", "1", *TRI_ARGS)
            src = td
        M = f = None
        if best_dir is not None and best >= 3:
            R1, C1, R2, C2 = [], [], [], []
            for im in cm.read_images(best_dir).values():
                if im.name.startswith(n + SEP) and _registered(im):
                    o = own[split_bname(im.name)[1]]
                    R1.append(o[0]); C1.append(o[1]); R2.append(im.R); C2.append(im.center)
            try:
                M, f = fit_sim3(R1, C1, R2, C2)
            except ValueError:
                pass
        if not opts.keep_work:
            shutil.rmtree(w, ignore_errors=True)       # models per round are ~1 GB each
        return M, f, best

    plan = []
    if mine:
        plan.append(("contacts", mine))
        cams_only = [c for c in mine if c.get("kind") != "door"]
        if cams_only and len(cams_only) < len(mine):
            plan.append(("camera_contacts", cams_only))
    if (opts.broad_fallback or not mine) and not retry:
        plan.append(("broad", None))
    broad_matched = not mine            # unreached sections got broad pairs in step 3
    for tag, cts in plan:
        if tag == "broad" and not broad_matched:
            match(broad_pairs(n, placed, P0, opts), f"broad_{n}")
            broad_matched = True
        M, f, got = attempt(tag, cts)
        why = (None if (f or {}).get("method") == "rigid" else rigid_log[-1]["rejected"] if rigid_log[-1].get("look_alike")
               else judge_fit(f, M, start[n], opts))
        rec["attempts"].append({"tag": tag, "registered": got, "fit": f, "rejected": why,
                                "vs_start": None if M is None else compare(M, start[n])})
        if why is None:
            rec.update(M=M.tolist(), fit=f, registered=got, used=tag)
            break
        log(f"{n}: alignment with {tag} rejected ({why})")
    if "M" not in rec:
        rec["M"] = with_mate(n, mine, C["unreached"], cur, start).tolist()
        rec["weak"] = True
    rec["vs_start"] = compare(np.array(rec["M"]), start[n])
    v = rec["vs_start"]
    log(f"{n}: " + (f"placed by its images ({rec['used'].replace('_', ' ')})" if "used" in rec else
                    "not placed by its images, it keeps merge's place (or follows the section it is joined to)")
        + f"; moved {float(np.hypot(*v['dxy'])):.2f} m, turned {abs(v['yaw_deg']):.1f} deg, size x{v['scale']:.3f}")
    return rec


def gauge_and_report(J: cm.Model, S: dict, start: dict, ref: str, IA: dict, C: dict, place: dict | None = None,
                     tied: list | None = None) -> dict:
    """Moves J (in place) so the reference section's images match its start placement, then fits each section's
    final similarity. Report: per section matrix_4x4, vs_start, fit, weak, bend, cross tracks per contact.
    tied (pairs of sections): groups without the reference section float in the BA (nothing holds their size or
    position), so each goes back to place = the placements of step 4."""
    Jp = {im.name: (im.R, im.center) for im in J.images.values()}
    Pr = poses(S[ref].model, start[ref])
    nm = [n for n in Jp if n.startswith(ref + SEP)]
    G, gfit = fit_sim3([Jp[n][0] for n in nm], [Jp[n][1] for n in nm],
                       [Pr[split_bname(n)[1]][0] for n in nm], [Pr[split_bname(n)[1]][1] for n in nm],
                       rot_tol=1.0, pos_tol=0.05)
    move_model(J, G)
    loose: set[str] = set()
    if tied is not None and place:
        for g in groups(list(S), tied):
            if ref not in g:
                move_group(J, S, g, place)
                loose |= g
    Jp = {im.name: (im.R, im.center) for im in J.images.values()}
    rep = {"version": 1, "ref": ref, "order": C["order"], "gauge_fit": gfit, "sections": {}, "contacts": C["contacts"]}
    for n in S:
        own = poses(S[n].model)
        nm = [x for x in Jp if x.startswith(n + SEP)]
        if n == ref:
            Mf, ff = start[n], gfit
        elif S[n].pinned:       # placed by hand: kept; its cameras in the building model put back where it says
            Mf, ff = start[n], {"pinned": True}
            Ps = poses(S[n].model, start[n])
            for im in J.images.values():
                if im.name.startswith(n + SEP):
                    R, Cc = Ps[split_bname(im.name)[1]]
                    im.q = plyio.mat_to_quat(R[None])[0]
                    im.t = -R @ Cc
        else:
            Mf, ff = fit_sim3([own[split_bname(x)[1]][0] for x in nm], [own[split_bname(x)[1]][1] for x in nm],
                              [Jp[x][0] for x in nm], [Jp[x][1] for x in nm], rot_tol=2.0, pos_tol=0.10)
        rep["sections"][n] = {"matrix_4x4": [[round(float(v), 10) for v in r] for r in Mf],
                              "start_matrix_4x4": [[round(float(v), 10) for v in r] for r in start[n]],
                              "vs_start": compare(Mf, start[n]), "fit": ff, "images": len(nm),
                              "weak_init": bool(IA.get(n, {}).get("weak", False)), "is_ref": n == ref,
                              "bend": bend(own, {split_bname(x)[1]: Jp[x] for x in nm}, Mf),
                              **({"untied": True} if n in loose else {}), **({"pinned": True} if S[n].pinned else {})}
    # cross-section tracks near each contact (how strongly sections are tied)
    sec_of = {im.id: split_bname(im.name)[0] for im in J.images.values()}
    for c in rep["contacts"]:
        c["tracks"] = 0
    for p in J.points.values():
        tr = np.asarray(p.track)
        ss = {sec_of[int(i)] for i in tr[:, 0]}
        if len(ss) < 2:
            continue
        for c in rep["contacts"]:
            if c["a"] in ss and c["b"] in ss and np.hypot(p.xyz[0] - c["xy"][0], p.xyz[1] - c["xy"][1]) <= 2.5 \
                    and ("z" not in c or abs(p.xyz[2] - c["z"]) <= MAX_DZ + 0.5):
                c["tracks"] += 1
    return rep
