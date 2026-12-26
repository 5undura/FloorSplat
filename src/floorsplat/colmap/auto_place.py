"""Placement without a floor plan (merge, no plan.json): put every section in one building frame from images alone.

Why: the floor-plan route is what places sections for the validation building. Someone with only videos (no plan)
got "sections without placement" at merge as soon as there were two sections.

1 frame    Each section model on its own: up = pair_verify.up_direction (horizon level, gimbal or a steady hand),
           scale = assumed camera height / camera height above the floor measured from the points
           (scale_cue.measure_floor), floor at z = 0, median camera at x = y = 0. If no floor is found the scale comes
           from the median step between consecutive cameras (FALLBACK_STEP m: a slow walk at the extract defaults),
           which is rough; the report says which one was used.
2 attach   Sections in project.yaml order. Section k is attached to an already placed section by the seam image
           alignment of colmap/seam_register.align_pair in "even" mode: no start placement is trusted, images are
           sampled evenly over each video and every A x B pair is matched. (Until 12-24 two thirds came from the ends
           of the videos: 7 of 12 placed on a public flat, against 11 of 12, experiments/first_search.) Placed sections are tried newest first. M_k = M_ref @ S.
3 dense    A section that attached to nothing: the same with many more images, spread evenly over both videos. Step 2
           looks at a long corridor only every ~20 images, which can miss a door. Every placed section
           is tried; two that put it in different places = not used.
4 layout   Still nothing: candidate positions from its own local floor plan (colmap/layout_place.py:
           walls, seen-empty space, walked path against everything placed so far), then the image alignment again from
           each candidate, now with only the images that would face each other there. The images decide: no candidate
           confirmed, or two that contradict each other = not placed. Section attached this way = "auto_layout".
5 pieces   Sections that attach to nothing placed so far are tried among themselves the same way (steps 2 to 4, same limits):
           the first of them starts a new piece, whatever attaches joins it, and so on with the rest. No pair of
           sections is searched twice. Until 12-25 sections only ever joined the first one's group; on a public corridor
           floor the first section touched no other, so two that did share a view were never compared
           (experiments/slugtrails).
6 fallback A section or piece that attaches to nothing is put beside the others (no overlap) and flagged; a piece moves as
           one. The result still opens, and merged/layout.json (no plan: the GUI's "Adjust position in the building"
           needs one) can fix it.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from . import layout_place, model as cmodel, seam_register
from .pair_verify import level_rotation
from .scale_cue import STEP_GUESS, measure_floor_any_unit

FALLBACK_STEP = STEP_GUESS     # m between consecutive kept frames when no floor is visible (rough)
GAP = 2.0                # m between unattached sections placed side by side
WORK = "auto_place"
LAYOUT_TRY = 5           # candidate positions tried per section and search
LAYOUT_MAX_CHANGE = 1.5  # m: the images must agree with the candidate they started from
LAYOUT_MIN_IMAGES = 4    # images enough when they land on the candidate itself (paper_e1 12-23: room3 at 0.08 m had 5 of 6)
DENSE_MIN_IMAGES = 20    # dense search, image by image alignment: images that must agree (more images = more chance fits)
RIVAL = 0.5              # another position confirmed by this share of the best one's images = ambiguous
MIN_SHARE = 0.6          # of the matches must agree before images are attached one by one, which joined a look-alike place 32 m off.
                         # Not for places the vote accepts (RIGID_SHARE): on four unseen floors it stopped no wrong join there and lost
                         # 2 of 7 right ones (experiments/false_joins)
SURE_SHARE = 0.7         # joined with a smaller share: warn. Wrong joins of sound sections had 0.51 to 0.66; chosen after the test
MIN_SPREAD_ENDS = 0.25   # m: the overlap between two videos is often only a few metres of walking


def section_frame(m: cmodel.Model, cam_height: float = 1.4) -> tuple[np.ndarray, dict]:
    """4x4 from section model coordinates to a level, roughly metric frame (floor z = 0, cameras around x = y = 0)."""
    names, Rw, C, _ = seam_register.cam_table(m)
    rec: dict = {"images": len(names)}
    if len(C) < 3:
        return np.eye(4), {**rec, "scale_from": "none (too few cameras)", "scale": 1.0}
    Q = level_rotation(Rw, C)
    Cl = C @ Q.T
    pts = list(m.points.values())
    X = np.array([p.xyz for p in pts]) @ Q.T if pts else np.zeros((0, 3))
    tl = np.array([len(p.track) for p in pts]) if pts else None
    meas = measure_floor_any_unit(Cl, X, tl, cam_height)       # COLMAP units are arbitrary
    if meas.get("ok") and meas["cam_height"] > 0:
        # P19 (12-17): scale from the median camera height above the measured floor, like walls.detect's frame. The
        # floor-peak height (meas cam_height, a mode of point-minus-nearest-camera z) differs from it, so cameras
        # landed at 1.16-1.19 m instead of cam_height on three sections. The peak value is kept when the two disagree
        # by more than 2x (a bad floor_z).
        floor = meas["floor_z"]
        h_med = float(np.median(Cl[:, 2])) - floor
        h = h_med if 0.5 < h_med / meas["cam_height"] < 2.0 else meas["cam_height"]
        s = cam_height / h
        if h != h_med:
            floor = float(np.median(Cl[:, 2])) - h
        rec.update(scale_from="camera height", cam_height_model=round(h, 5),
                   cam_height_peak=round(meas["cam_height"], 5), cam_height_median=round(h_med, 5),
                   unit_guess_from=meas.get("unit_guess_from"), cam_height_chunks=meas.get("cam_height_chunks"))
        if meas.get("unsure"):
            rec["size_unsure"] = meas["unsure"]
    else:
        s = meas.get("unit_guess", 1.0)                         # FALLBACK_STEP m per camera step
        floor = float(np.median(Cl[:, 2])) - cam_height / s
        how = "none measured, size from the lowest points" if meas.get("unit_guess_from") == "lowest points" else "camera step"
        rec.update(scale_from=f"{how} (no floor: {meas.get('reason', '-')})")
    M = np.eye(4)
    M[:3, :3] = s * Q
    c = s * np.median(Cl, 0)
    M[:3, 3] = [-c[0], -c[1], -s * floor]
    rec["scale"] = round(float(s), 6)
    return M, rec


def walls_frame(m: cmodel.Model, F: np.ndarray, m_per_unit: float | None = None, unsure: str | None = None) -> tuple[np.ndarray, dict]:
    """Section frame from walls.detect (planes.json "frame": model -> level metric frame, floor z = 0, refitted on the
    detected floor plane), cameras moved to x = y = 0 like section_frame. 12-17: merge re-measured the floor with
    scale_cue alone and came out 14-17% smaller than walls on every detected section (corridor12 x1.156 vs 1.391,
    room5 x0.310 vs 0.366), so the final PLY and the planes/seeds disagreed in size."""
    M = np.asarray(F, float).copy()
    _, _, C, _ = seam_register.cam_table(m)
    if len(C):
        c = np.median(C @ M[:3, :3].T + M[:3, 3], 0)
        M[:2, 3] -= c[:2]
    s = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
    return M, {"images": len(C), "scale_from": "walls floor plane (planes.json frame)", "scale": round(s, 6),
               "m_per_unit": m_per_unit, **({"size_unsure": unsure} if unsure else {})}


def _extent(M: np.ndarray, C: np.ndarray, X: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Placed bounds of the cameras C, widened to the bulk (1-99 %) of the section's splats X when given (review
    12-17: from the cameras alone a 5 m room walked in a 2 m loop was put 2 m beside the next and the two overlapped)."""
    P = np.asarray(C, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    lo, hi = (P.min(0), P.max(0)) if len(P) else (np.full(3, np.inf), np.full(3, -np.inf))
    if X is not None and len(X):
        Q = np.quantile(X @ M[:3, :3].T + M[:3, 3], [0.01, 0.99], axis=0)
        lo, hi = np.minimum(lo, Q[0]), np.maximum(hi, Q[1])
    return lo, hi


def _placed_cams(src) -> np.ndarray | None:
    if src is None:
        return None
    try:
        return seam_register.cam_table(cmodel.read_model(src.model_dir))[2]
    except (FileNotFoundError, OSError, ValueError):
        return None


def _same_place(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> bool:
    """Two placements of the cameras C agree (median distance under 0.5 m)."""
    return float(np.median(np.linalg.norm((C @ A[:3, :3].T + A[:3, 3]) - (C @ B[:3, :3].T + B[:3, 3]), axis=1))) < 0.5


def _confirms(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> bool:
    """A, from a few images, is the candidate B itself: same place, direction (10 deg) and size (15%)."""
    a, b = (np.asarray(M, float)[:3, :3] for M in (A, B))
    sa, sb = np.cbrt(np.linalg.det(a)), np.cbrt(np.linalg.det(b))
    ang = np.degrees(np.arccos(np.clip((np.trace((a / sa).T @ (b / sb)) - 1) / 2, -1, 1)))
    return _same_place(A, B, C) and ang <= 10 and 1 / 1.15 <= sa / sb <= 1.15


def by_dense(n: str, M0: np.ndarray, src, refs: list, exe: str | None, root: Path, opts: seam_register.Opts, images: int,
             extract_args=(), match_args=(), log=lambda m: None, guess: bool = False) -> tuple[dict | None, list]:
    """Image alignment with up to `images` images per section, evenly over both videos. refs: [(name, 4x4, Source)].
    -> ({"matrix", "ref", "seam"} or None, [{"ref", "reason"}]).
    Why: paper_e1 (12-23): room3 matched corridor1 on 356 of 538 images in link (up to 150 x 250 images), where the
    60 sampled here found nothing."""
    dense = seam_register.Opts(**{**opts.__dict__, "select": "even", "max_images": images,
                                  "min_images": max(opts.min_images, DENSE_MIN_IMAGES), "min_spread": MIN_SPREAD_ENDS,
                                  "min_share": MIN_SHARE})
    good, tried = [], []
    for ref, Mr, sr in refs:
        S, a = seam_register.align_pair(exe, sr, src, Mr, M0, root / WORK / f"{n}__{ref}_dense", dense, log,
                                        extract_args, match_args, b_scale_guess=guess)
        if S is None:
            tried.append({"ref": ref, "reason": a.get("reason")})
            log(f"{n}: not attached to {ref} with {images} images: {a.get('reason')}")
        else:
            good.append((int(a.get("inliers") or 0), {"matrix": Mr @ S, "ref": ref, "seam": a}))
    if not good:
        return None, tried
    good.sort(key=lambda g: -g[0])
    C = seam_register.cam_table(cmodel.read_model(src.model_dir))[2]
    best = good[0]
    rivals = [g for g in good[1:] if g[0] >= RIVAL * best[0] and not _same_place(g[1]["matrix"], best[1]["matrix"], C)]
    if rivals:
        why = "images put it in different places: rooms or corridors look alike"
        log(f"{n}: {', '.join(g[1]['ref'] for g in [best, *rivals])}: {why}")
        return None, tried + [{"ref": g[1]["ref"], "reason": why} for g in [best, *rivals]]
    return best[1], tried


def by_layout(n: str, M0: np.ndarray, src, refs: list, exe: str | None, root: Path, opts: seam_register.Opts,
              extract_args=(), match_args=(), log=lambda m: None, guess: bool = False) -> tuple[dict | None, dict]:
    """Candidate positions of section n from local floor plans, each checked by images. refs: [(name, 4x4, Source)].
    -> ({"matrix", "ref", "seam"} or None, record). See layout_place."""
    ref_models = {k: (np.asarray(M, float), cmodel.read_model(s.model_dir), s) for k, M, s in refs}
    m = cmodel.read_model(src.model_dir)
    ref_cells = layout_place.join([layout_place.cells(rm, M) for M, rm, _ in ref_models.values()])
    sec_cells = layout_place.cells(m, M0)
    rec: dict = {"candidates": []}
    near = seam_register.Opts(**{**opts.__dict__, "select": "near", "min_spread": MIN_SPREAD_ENDS,
                                 "max_change": LAYOUT_MAX_CHANGE,
                                 "min_images": min(opts.min_images, LAYOUT_MIN_IMAGES)})
    C = seam_register.cam_table(m)[2]
    cand, good = [], []

    def check(i: int, c: dict) -> None:
        M = c["M"] @ M0
        P = C @ M[:3, :3].T + M[:3, 3]
        r = {"matrix_4x4": np.round(M, 6).tolist(), **{k: round(float(c[k]), 3) for k in
                                                       ("score", "matched_m", "conflict", "yaw_deg", "scale")}, "images": []}
        rec["candidates"].append(r)
        count = {}
        for k, (Mr, rm, _) in ref_models.items():
            Q = seam_register.cam_table(rm)[2] @ Mr[:3, :3].T + Mr[:3, 3]
            d = np.linalg.norm(P[:, None, :2] - Q[None, ::3, :2], axis=2).min(1)
            count[k] = int((d < near.dist).sum())
        for k in sorted(count, key=count.get, reverse=True)[:2]:
            if count[k] < opts.min_images:
                continue
            Mr, _, sr = ref_models[k]
            S, a = seam_register.align_pair(exe, sr, src, Mr, M, root / WORK / f"{n}__{k}_layout{i + 1}", near, log,
                                            extract_args, match_args, b_scale_guess=guess)
            if S is not None and (a.get("inliers") or 0) < opts.min_images and not _confirms(Mr @ S, M, C):
                S, a = None, {**a, "reason": f"only {a.get('inliers')} images, and they put it somewhere else"}
            r["images"].append({"ref": k, "ok": S is not None, "inliers": a.get("inliers"), "reason": a.get("reason")})
            if S is not None:
                good.append((int(a.get("inliers") or 0), i, {"matrix": Mr @ S, "ref": k, "seam": a}))
                break

    # the usual spread of size guesses first; a size far off (30%) is only searched when that confirms nothing
    for scales, sigma in ((layout_place.SCALES, layout_place.SCALE_SIGMA), (layout_place.WIDE_SCALES, layout_place.WIDE_SIGMA)):
        found = [c for c in layout_place.candidates(ref_cells, sec_cells, LAYOUT_TRY, scales, sigma)
                 if not any(_same_place(c["M"] @ M0, o["M"] @ M0, C) for o in cand)]
        for c in found:
            cand.append(c)
            check(len(cand) - 1, c)
        if good:
            break
    log(f"{n}: {len(cand)} candidate positions from the local floor plan, {len(good)} confirmed by images")
    if not good:
        rec["reason"] = "no candidate position confirmed by images" if cand else "no candidate position"
        return None, rec
    good.sort(key=lambda g: -g[0])
    best = good[0]
    rivals = [g for g in good[1:] if g[0] >= RIVAL * best[0] and not _same_place(g[2]["matrix"], best[2]["matrix"], C)]
    if rivals:
        rec["reason"] = (f"images confirm {1 + len(rivals)} different positions (candidates "
                         f"{', '.join(str(g[1] + 1) for g in [best, *rivals])}): rooms or corridors look alike")
        return None, rec
    rec["used"] = best[1] + 1
    return best[2], rec


def place(names: list[str], sources: dict, exe: str | None, root: Path, opts: seam_register.Opts,
          cam_height: float = 1.4, extract_args=(), match_args=(), log=lambda m: None,
          given: dict | None = None, extents: dict | None = None, placed: dict | None = None,
          anchor: str | None = None, layout: bool = True, dense: int = 0,
          tape: bool = False) -> dict[str, dict]:
    """{name: {"matrix": 4x4, "source": "auto_images"|"auto_layout"|"auto_frame"|"auto_beside", ...}} for sections with a model.
    sources: {name: seam_register.Source | None}. given: {name: (4x4 frame, m_per_unit)} from walls.detect planes.json
    (same model) used instead of measuring the floor again. extents: {name: (N, 3) splat centres in model coords} so
    sections put side by side do not overlap.
    placed: {name: (4x4, seam_register.Source | None)} sections already placed (by hand or layout.json): references
    to attach to (not returned). With placed, only `anchor` (the project's first section) gets its own frame
    (auto_frame, it defines the building frame the hand placements were made in); the others attach or go beside.
    Sections joined to each other but to nothing else ("piece"): the first one is auto_beside, the others name what they
    are attached to in "ref", and all have "beside_group": [names of the piece].
    dense: images per section of the second search (0 = off). tape: the project has tape-measured lengths."""
    placed = {k: v for k, v in (placed or {}).items() if k not in names}
    out: dict[str, dict] = {}
    frames, cams = {}, {}
    hint = ("The lengths in scale.known_length set the true size after placing" if tape else
            "Add a tape-measured distance under scale.known_length for true size")
    for n in names:
        src = sources.get(n)
        if src is None:
            continue
        try:
            m = cmodel.read_model(src.model_dir)
        except (FileNotFoundError, OSError, ValueError) as e:
            log(f"{n}: auto placement skipped, model read failed: {e}")
            continue
        g = (given or {}).get(n)
        frames[n] = walls_frame(m, *g) if g is not None else section_frame(m, cam_height)
        cams[n] = seam_register.cam_table(m)[2]
        log(f"{n}: level frame, scale from {frames[n][1]['scale_from']} (x{frames[n][1]['scale']})")
        if str(frames[n][1]["scale_from"]).startswith(("camera step", "none")):
            log(f"warning: {n} size is a guess ({STEP_GUESS} m between frames; photo sets are often far sparser). " + hint)
        elif frames[n][1].get("size_unsure"):
            log(f"warning: {n} size may be off ({frames[n][1]['size_unsure']}). " + hint)
    opts = seam_register.Opts(**{**opts.__dict__, "features": root / WORK / "features"})
    shutil.rmtree(opts.features, ignore_errors=True)         # left over from a run that was cut off
    first = seam_register.Opts(**{**opts.__dict__, "select": "even", "min_spread": MIN_SPREAD_ENDS, "min_share": MIN_SHARE})
    dense = dense if dense > opts.max_images else 0

    def guessed(rec):
        return str(rec.get("scale_from", "")).startswith(("camera step", "none")) or bool(rec.get("size_unsure"))

    def grow(todo: list[str], out: dict, placed: dict) -> tuple[dict[str, list], dict[str, dict]]:
        """Attach the sections todo to placed and to each other, into out; without anything placed the first one starts.
        -> ({section left over: what was tried}, {section: record of the floor-plan search})."""
        lost: dict[str, list] = {}

        def usable_refs():
            return [(k, v[0], v[1]) for k, v in placed.items() if v[1] is not None] + \
                [(k, o["matrix"], sources[k]) for k, o in out.items()]
        for n in todo:
            M0, frec = frames[n]
            if (not out and not placed) or n == anchor:
                out[n] = {"matrix": M0, "source": "auto_frame", "frame": frec}
                continue
            tried = []
            for ref, M_ref, src_ref in reversed(usable_refs()):
                S, rec = seam_register.align_pair(exe, src_ref, sources[n], M_ref, M0,
                                                  root / WORK / f"{n}__{ref}", first, log, extract_args, match_args,
                                                  b_scale_guess=guessed(frec))
                if S is not None:
                    out[n] = {"matrix": M_ref @ S, "source": "auto_images", "ref": ref, "frame": frec,
                              "seam": rec}
                    log(f"{n}: attached to {ref} from images ({rec.get('inliers')} of {rec.get('registered_b')} images, "
                        f"resid {rec['resid_cm']['rms']} cm)")
                    break
                tried.append({"ref": ref, "reason": rec.get("reason")})
                log(f"{n}: not attached to {ref}: {rec.get('reason')}")
            else:
                lost[n] = tried
        maybe: dict[str, dict] = {}
        again = (layout or dense > 0) and bool(lost)
        while again:                                 # a section placed this way may be what the next one touches
            again = False
            for n in list(lost):
                M0, frec = frames[n]
                refs = usable_refs()
                if not refs:
                    continue
                if dense:
                    got, t = by_dense(n, M0, sources[n], refs, exe, root, opts, dense, extract_args, match_args, log,
                                      guessed(frec))
                    if got is not None:
                        out[n] = {**got, "source": "auto_images", "search": "dense", "frame": frec, "tried": lost.pop(n) + t}
                        log(f"{n}: attached to {got['ref']} with more images ({got['seam'].get('inliers')} of "
                            f"{got['seam'].get('registered_b')})")
                        again = bool(lost)
                        continue
                if not layout:
                    continue
                got, maybe[n] = by_layout(n, M0, sources[n], refs, exe, root, opts, extract_args, match_args, log,
                                          guessed(frec))
                if got is not None:
                    out[n] = {**got, "source": "auto_layout", "frame": frec, "tried": lost.pop(n), "layout": maybe[n]}
                    log(f"{n}: attached to {got['ref']} from its local floor plan, confirmed by "
                        f"{got['seam'].get('inliers')} images")
                    again = bool(lost)
        return lost, maybe

    lost, maybe = grow([n for n in names if n in frames], out, placed)
    tried = {n: list(t) for n, t in lost.items()}
    ex = extents or {}
    while lost:
        t0, piece = time.time(), {}
        left = list(lost)
        lost, again = grow(left, piece, {})
        for n, t in lost.items():
            tried[n] += t
        for n, rec in again.items():
            maybe.setdefault(n, rec)             # the search against the sections placed first is the one to report
        if len(left) > 1:
            log(f"{', '.join(left)}: tried among themselves ({time.time() - t0:.0f} s)"
                + (f": {' + '.join(piece)} joined into one piece" if len(piece) > 1 else f": nothing attaches to {left[0]}"))
        his = [_extent(o["matrix"], cams[k], ex.get(k))[1][0] for k, o in out.items()]
        for k, (Mk, sk) in placed.items():
            Ck = _placed_cams(sk)
            if Ck is not None or ex.get(k) is not None:
                his.append(_extent(Mk, Ck if Ck is not None else np.zeros((0, 3)), ex.get(k))[1][0])
        if not his:                              # nothing placed has a model or splats: keep its own frame
            out.update(piece)
            continue
        T = np.eye(4)
        T[0, 3] = max(his) + GAP - min(_extent(o["matrix"], cams[k], ex.get(k))[0][0] for k, o in piece.items())
        head, *more = piece
        for n, o in piece.items():
            out[n] = {**o, "matrix": T @ o["matrix"], **({"beside_group": list(piece)} if more else {})}
            if n != head:
                out[n]["tried"] = tried[n] + o.get("tried", [])
            elif maybe.get(n):
                out[n]["layout"] = maybe[n]
        how = (f"change the last column (x, y shift in metres) of {'its' if not more else head + chr(39) + 's'} matrix_4x4, "
               "set its \"source\" to \"manual\" so the next merge keeps it, then `floorsplat run <project> --rerun merge`"
               + (f" ({', '.join(more)} will follow it)" if more else "") + "; or film an overlap between videos")
        out[head].update(source="auto_beside", tried=tried[head], warning=(
            "no overlapping images with any placed section: put beside the others. " if not more else
            f"joined with {', '.join(more)} from images, but no overlapping images with any other section: put beside the "
            "others as one piece. ") + f"Fix it in merged/layout.json: {how}")
        log(f"{head}: WARNING {out[head]['warning']}")
    for n, o in out.items():
        if w := unsure_join(o):
            o["warning"] = f"{w} {o['warning']}" if o.get("warning") else w
            log(f"{n}: WARNING {w}")
    shutil.rmtree(opts.features, ignore_errors=True)         # only for this call: finished pairs keep their result.json
    return out


def unsure_join(rec: dict) -> str | None:
    """A place found by images on which only part of the matches agree: right ones are among them, and look-alike ones."""
    share = ((rec.get("seam") or {}).get("rigid") or {}).get("share")
    if share is None or share >= SURE_SHARE or not rec.get("ref"):
        return None
    return (f"joined to {rec['ref']} from images, but only {share:.0%} of the matches agree on this place. It may be another place that "
            "looks the same (corridor, stairwell): look in a viewer before training.")
