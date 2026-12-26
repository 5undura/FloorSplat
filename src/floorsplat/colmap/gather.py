"""Bring back the part of a video that is not in the model used, without a floor plan and without filming again.

COLMAP leaves a section in several models where the video turns fast or something passes close to the camera: extract drops
the blurred frames there, so the next kept one is up to a second later and shares hardly any match (experiments/partial_room).

1 shared   a second model that has images in common with the largest one is laid on it by them (model_merger, bundle adjustment)
2 between  at every place where a model ends, frames left out by extract are added in a copy of the database and matched with
           their neighbours, and COLMAP goes on from the model with lower limits for adding an image (LOOSE)
Low limits also lay a part on a place that only looks the same. So a result is kept only if the images filmed right
after each other agree with it (seam.py: no place wrong, and none more that nothing holds together) and it is not bent
(bend.py). The other models are looked at the same way before they are laid on the largest: one came out bent by 20 degrees.
The frames added for this are taken out of the model again: they are blurred, training should not see them.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable

import numpy as np

from . import bend, excursion, model as cmodel, seam

MIN_PART = 10            # images: smaller models, gaps and gains are left alone
MIN_SHARED = 6           # images in both models
AGREE = 0.8              # share of them that must lie on each other
AGREE_DEG = 5.0
AGREE_STEPS = 2.0        # times the median distance between consecutive images
PER_S = 15.0             # frames per second around a break
AROUND = 3               # kept frames on each side of a break between which frames are added too
AHEAD = 20               # frames an added one is matched with, on each side
ROUNDS = 3
# multiple_models 0: COLMAP writes only the model it went on from, but would go on to start others from the images left
LOOSE = ["--Mapper.abs_pose_min_num_inliers", "15", "--Mapper.abs_pose_min_inlier_ratio", "0.15", "--Mapper.multiple_models", "0",
         "--Mapper.ba_global_function_tolerance", "1e-7", "--Mapper.ba_local_function_tolerance", "1e-7"]


def runs(frames: list[str], old: set[str], now: set[str]) -> list[dict]:
    """Stretches of MIN_PART or more images that were brought back: first and last image, number."""
    out: list[list[str]] = [[]]
    for n in frames:
        if n in old:
            out.append([])
        elif n in now:
            out[-1].append(n)
    return [{"from": r[0], "to": r[-1], "images": len(r)} for r in out if len(r) >= MIN_PART]


def without(args, given) -> list[str]:
    """Options (name, value, ...) of args that are not in given: COLMAP refuses an option given twice."""
    args = [str(a) for a in args]
    return [x for k, v in zip(args[::2], args[1::2]) if k not in given for x in (k, v)]


def names_of(m: cmodel.Model) -> set[str]:
    return {im.name for im in m.images.values()}


def models_in(sparse: Path) -> list[tuple[Path, cmodel.Model]]:
    """Models of MIN_PART images or more, largest first."""
    out = []
    for d in sorted(p for p in sparse.iterdir() if p.is_dir()):
        try:
            if cmodel.count_images(d) >= MIN_PART:
                out.append((d, cmodel.read_model(d)))
        except (OSError, ValueError, EOFError):
            continue
    return sorted(out, key=lambda t: -len(t[1].images))


def agreement(A: cmodel.Model, B: cmodel.Model) -> tuple[int, int, set[str]]:
    """(images in both, how many of them lie on each other once B is laid on A, the ones that do not)."""
    from .sfm_link import fit_sim3
    a, b = ({im.name: im for im in m.images.values()} for m in (A, B))
    both = sorted(a.keys() & b.keys())
    if len(both) < 3:
        return len(both), 0, set()
    C = np.array([a[n].center for n in sorted(a)])
    step = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    tol = max(AGREE_STEPS * step, 1e-9)
    try:
        M, _ = fit_sim3([b[n].R for n in both], [b[n].center for n in both], [a[n].R for n in both],
                        [a[n].center for n in both], rot_tol=AGREE_DEG, pos_tol=tol)
    except (ValueError, np.linalg.LinAlgError):
        return len(both), 0, set()
    R = M[:3, :3] / np.cbrt(np.linalg.det(M[:3, :3]))
    apart = {n for n in both if np.linalg.norm(M[:3, :3] @ b[n].center + M[:3, 3] - a[n].center) >= tol
             or np.trace(a[n].R @ R @ b[n].R.T) <= 1 + 2 * np.cos(np.radians(AGREE_DEG))}
    return len(both), len(both) - len(apart), apart


def breaks(frames: list[str], models: list[cmodel.Model]) -> list[int]:
    """k where frames[k] and frames[k + 1] are not in the same model (each frame counts for the largest model it is in)."""
    own = {}
    for k, m in enumerate(models):
        for n in names_of(m):
            own.setdefault(n, k)
    o = [own.get(n, -1) for n in frames]
    return [k for k in range(len(o) - 1) if o[k] != o[k + 1]]


def number(name: str) -> int:
    """Frame number in the video (names from extract: f_<count>_<frame number>.jpg)."""
    return int(Path(name).stem.split("_")[-1])


def wanted(frames: list[str], at: list[int], fps: float) -> list[int]:
    """Numbers of the video frames to add around the breaks."""
    no, step = [number(n) for n in frames], max(1, round(fps / PER_S))
    out: set[int] = set()
    for k in at:
        for i in range(max(0, k - AROUND), min(len(no) - 1, k + AROUND + 1)):
            out |= set(range(no[i] + step, no[i + 1], step))
    return sorted(out - set(no))


def rename(f: Path, frames: list[str]) -> str:
    """Give an added frame a name that sorts between the kept ones: seam.py and others take the order from the names."""
    before = [x for x in frames if number(x) < number(f.name)][-1]
    name = f"{before.rsplit('_', 1)[0]}_{number(f.name):06d}{f.suffix}"
    f.replace(f.with_name(name))
    return name


def neighbours(frames: list[str], new: list[str]) -> list[tuple[str, str]]:
    al, new_ = sorted([*frames, *new], key=number), set(new)
    return [(a, b) for i, a in enumerate(al) for b in al[i + 1:i + 1 + AHEAD] if a in new_ or b in new_]


def copy_db(src: Path, dst: Path) -> None:
    with closing(sqlite3.connect(str(src))) as a, closing(sqlite3.connect(str(dst))) as b:
        a.backup(b)                      # also what COLMAP left in db.db-wal


def link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:                      # another file system, or one without hard links
        shutil.copyfile(src, dst)


def strays(m: cmodel.Model, new: set[str]) -> set[str]:
    """Images of new that jump away from the ones before and after them in the video and back (excursion.py)."""
    ims = list(m.images.values())
    found = excursion.find_excursions([im.name for im in ims], [im.R.T for im in ims], [im.center for im in ims])
    return excursion.excursion_images(found) & new


def holds(before: dict, after: dict) -> bool:
    """Whether seam.py sees nothing wrong in the larger model and no more places than before that nothing holds together."""
    return "wrong" in after and not after["wrong"] and len(after["loose"]) <= len(before.get("loose") or [])


def bent(m: cmodel.Model, images: Path) -> bool:
    """Whether the vertical edges say so. Not known (few images, no edges) = no."""
    try:
        return bool(bend.check(m, images).get("bent"))
    except Exception:  # noqa: BLE001
        return False


def gather(sparse: Path, frames_dir: Path, db: Path, work: Path, colmap: Callable, fps: float,
           save_frames: Callable[[list[int], Path], list[str]], log: Callable[[str], None] = lambda m: None,
           extract_args: tuple | list = (), match_args: tuple | list = (), mapper_args: tuple | list = ()) -> dict:
    """-> {"model": folder of the larger model or None, "before", "after": images, "steps": [...], "held": images after
    places that seam.py doubts without the added frames, but not with them}. sparse and db are not changed. save_frames(numbers, folder) -> names of
    the saved frames, ending in _<number>.jpg."""
    frames = sorted((f.name for f in frames_dir.iterdir() if f.suffix.lower() == ".jpg"), key=number)
    models = models_in(sparse)
    rec: dict = {"model": None, "steps": []}
    if not models:
        return rec
    cur_dir, cur = models[0]
    rec["before"] = rec["after"] = len(cur.images)
    if len(frames) - len(cur.images) < MIN_PART:
        return rec
    state = seam.check(cur, db)
    if state.get("wrong") or "wrong" not in state:
        rec["skipped"] = "the largest model has a misplaced part itself" if state.get("wrong") else state.get("skipped")
        return rec
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    if bent(cur, frames_dir):
        rec["skipped"] = "the largest model is bent itself"
        return rec
    rest = [m for _, m in models[1:]]
    dirs = [d for d, _ in models[1:]]
    dbx, added = db, []

    def merge_shared() -> None:
        nonlocal cur_dir, cur, state
        k = 0
        while k < len(rest):
            n, ok, apart = agreement(cur, rest[k])
            if n < MIN_SHARED or not names_of(rest[k]) - names_of(cur):
                k += 1
                continue
            step = {"how": "shared", "images": len(rest[k].images), "shared": n, "agree": ok, "used": False}
            rec["steps"].append(step)
            out = work / f"m{len(rec['steps'])}"
            step["fine"] = not seam.check(rest[k], dbx).get("wrong") and not bent(rest[k], work / "frames" if added else frames_dir)
            if ok >= AGREE * n and step["fine"]:
                for d in ("merged", "ba"):
                    (out / d).mkdir(parents=True)
                part = dirs[k]
                if apart:                # model_merger takes the place of a shared image from either model, also a wrong one
                    part = out / "part"
                    cmodel.write_model(cmodel.remove_images(rest[k], apart)[0], part)
                    step["apart"] = sorted(apart)
                r = colmap("model_merger", "--input_path1", cur_dir, "--input_path2", part, "--output_path", out / "merged")
                if r.ok and (out / "merged" / "images.bin").exists():
                    r = colmap("bundle_adjuster", "--input_path", out / "merged", "--output_path", out / "ba",
                               "--BundleAdjustment.refine_principal_point", "0")
                if r.ok and (out / "ba" / "images.bin").exists():
                    m = cmodel.read_model(out / "ba")
                    s = seam.check(m, dbx)
                    # the shared images hold the two together, so a place without matches between them is no objection
                    if len(m.images) > len(cur.images) and "wrong" in s and not s["wrong"] \
                            and not bent(m, work / "frames" if added else frames_dir):
                        step["used"], cur_dir, cur, state = True, out / "ba", m, s
            del rest[k], dirs[k]
            k = 0

    def go_on(round_: int) -> bool:
        nonlocal cur_dir, cur, state, dbx
        at = breaks(frames, [cur, *rest])
        want = [n for n in wanted(frames, at, fps) if n not in {number(x) for x in added}]
        if round_ and not want:
            return False
        w = work / f"g{round_}"
        (w / "sparse").mkdir(parents=True)
        d2 = w / "db.db"
        copy_db(dbx, d2)
        img = work / "frames"
        if not img.is_dir():             # COLMAP takes the colour of new points from the images: all in one folder
            img.mkdir()
            for f in frames:
                link(frames_dir / f, img / f)
        new = [rename(img / f, frames) for f in save_frames(want, img)] if want else []
        step = {"how": "between", "breaks": len(at), "frames": len(new), "used": False}
        rec["steps"].append(step)
        if new:
            (w / "new.txt").write_text("\n".join(new) + "\n", encoding="utf-8")
            (w / "pairs.txt").write_text("\n".join(f"{a} {b}" for a, b in neighbours([*frames, *added], new)) + "\n", encoding="utf-8")
            cam = str(next(iter(cur.cameras)))
            r = colmap("feature_extractor", "--database_path", d2, "--image_path", img, "--image_list_path", w / "new.txt",
                       "--ImageReader.existing_camera_id", cam, *extract_args)
            if r.ok:
                r = colmap("matches_importer", "--database_path", d2, "--match_list_path", w / "pairs.txt", "--match_type", "pairs", *match_args)
            if not r.ok:
                return False
        r = colmap("mapper", "--database_path", d2, "--image_path", img, "--input_path", cur_dir, "--output_path", w / "sparse",
                   *without(mapper_args, LOOSE), *LOOSE)
        if not (r.ok and (w / "sparse" / "images.bin").exists()):
            return False
        m = cmodel.read_model(w / "sparse")
        s = seam.check(m, d2)
        old = set(frames)
        step["images"], step["wrong"], step["loose"] = len(names_of(m) & old), len(s.get("wrong") or []), len(s.get("loose") or [])
        if step["images"] <= len(names_of(cur) & old) or not holds(state, s):
            return False
        step["bent"] = bent(m, img)
        if step["bent"]:
            return False
        step["used"] = True
        cur_dir, cur, state, dbx = w / "sparse", m, s, d2
        added.extend(new)
        return True

    merge_shared()
    for k in range(ROUNDS):
        if len(frames) - len(names_of(cur) & set(frames)) < MIN_PART or not go_on(k):
            break
        merge_shared()
    if not any(s["used"] for s in rec["steps"]):
        return rec
    lost = strays(cmodel.remove_images(cur, set(added))[0], names_of(cur) - names_of(models[0][1]))
    out, _ = cmodel.remove_images(cur, set(added) | lost)
    if len(out.images) - rec["before"] < MIN_PART:       # mapping on moves the whole model: not for a few images
        return {**rec, "skipped": f"only {len(out.images) - rec['before']} images more"}
    rec["left_out"] = sorted(lost)
    rec["runs"] = runs(frames, names_of(models[0][1]), names_of(out))
    final = work / "model"
    cmodel.write_model(out, final)
    rec.update(model=final, after=len(out.images))
    loose = {w["before"] for w in state.get("loose") or []}
    s = seam.check(out, db)
    rec["held"] = [w["before"] for key in ("wrong", "loose") for w in s.get(key) or [] if w["before"] not in loose]
    log(f"{len(out.images) - rec['before']} of {len(frames) - rec['before']} missing images brought back")
    return rec
