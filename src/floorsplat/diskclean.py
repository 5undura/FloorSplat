"""`floorsplat clean`: what a project keeps on disk that no later stage reads, and removing it on request.

Three kinds, removed only when named (`--remove work old inputs`):
- work:   COLMAP work of a finished link and of finished image alignments in merge. Their results stay (link.json,
          building model, result.json, logs). Nothing reads the rest; a rerun builds it from scratch anyway.
- old:    results moved aside by --rerun (_prev_<time>) and after failures (_failed_<time>).
- inputs: saved frames and COLMAP databases of a registered section. Training, merge, link and joint read
          data/images instead. Needed again only to redo registration: then start from `--rerun extract`, which reads
          the video or photos again, so a section whose source is missing is left alone.

Never listed: videos, photo folders, results, or anything that is really outside the project folder (behind a link). A folder that
holds one of the project's own sources is left out too."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .fsutil import is_dir_link, rmtree_force

KINDS = ("work", "old", "inputs")
OLD = re.compile(r".+_(prev|failed)_\d{8}_\d{6}(_\d+)?(\.\w+)?(_\d+)?")
LINK_KEEP = {"link.json", "building", "start.json", "contacts.json", "colmap.log"}
ALIGN_KEEP = {"result.json", "colmap.log"}
ALIGN_DIRS = ("auto_place", "seam_work")         # auto_place.WORK, seam_register.SEAM_DIR


@dataclass
class Item:
    kind: str
    path: Path                       # shown to the user
    why: str
    targets: list[Path] = field(default_factory=list)


def _files(p: Path):
    """(path, lstat) of every file under p, links not followed."""
    if p.is_symlink() or not is_dir_link(p) and p.is_file():
        yield p, os.lstat(p)
        return
    if is_dir_link(p):
        return
    for dp, dirs, fs in os.walk(p):
        dirs[:] = [d for d in dirs if not is_dir_link(Path(dp) / d)]
        for f in fs:
            try:
                yield Path(dp) / f, os.stat(Path(dp) / f, follow_symlinks=False)
            except OSError:
                pass


def freed(items: list[Item]) -> int:
    """Bytes the disk gets back. A hard-linked file counts only when all its names go (link and merge link their images
    to data/images: deleting those names frees nothing)."""
    seen: dict[tuple[int, int], list[int]] = {}
    paths: set[Path] = set()
    for it in items:
        for t in it.targets:
            for f, st in _files(t):
                if f not in paths:
                    paths.add(f)
                    seen.setdefault((st.st_dev, st.st_ino), [0, st.st_nlink, st.st_size])[0] += 1
    return sum(size for n, links, size in seen.values() if n >= links)


def _children(d: Path) -> list[Path]:
    try:
        return [] if is_dir_link(d) else sorted(d.iterdir())
    except OSError:
        return []


def _source(sec, root: Path) -> Path | None:
    v = getattr(sec, "images", None) or getattr(sec, "video", None)
    if not v:
        return None
    return Path(v) if Path(v).is_absolute() else Path(root) / v


def _source_there(sec, root: Path) -> bool:
    s = _source(sec, root)
    if s is None:
        return False
    if getattr(sec, "images", None):
        from .stages.extract import list_photos
        return s.is_dir() and bool(list_photos(s))
    return s.is_file()


def _own_images(sp) -> bool:
    """data/images holds its own files (not links into frames/)."""
    ims = [f for f in _children(sp.data / "images") if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return bool(ims) and not any(f.is_symlink() for f in ims)


def find(project, done: set[tuple[str, str]]) -> list[Item]:
    """done: finished (section or '*', stage) pairs (stages.base.status)."""
    out: list[Item] = []
    if ("*", "link") in done and project.link_json.is_file() and project.link_model.is_dir():
        t = [c for c in _children(project.link) if c.name not in LINK_KEEP]
        out.append(Item("work", project.link, "link is finished; link.json and the building model stay", t))
    for name in ALIGN_DIRS:
        ds = [d for d in _children(project.merged / name) if (d / "result.json").is_file()]
        t = [c for d in ds for c in _children(d) if c.name not in ALIGN_KEEP]
        out.append(Item("work", project.merged / name, "finished image alignments; result.json stays and is reused", t))

    places = [project.root, project.merged]
    for _, sp in project.sections():
        places += [sp.root, sp.colmap, sp.train]
    out += [Item("old", c, "moved aside by a rerun or a failure", [c])
            for d in places for c in _children(d) if OLD.fullmatch(c.name)]

    for sec, sp in project.sections():
        if not {(sec.name, "register"), (sec.name, "diagnose")} <= done or not _own_images(sp) \
                or not _source_there(sec, project.root) or not sp.frames_done.is_file():
            continue
        frames = [f for f in _children(sp.frames) if re.fullmatch(r"f_\d+_\d+\.jpg", f.name)]
        dbs = [f for f in _children(sp.colmap) if re.fullmatch(r"db(_[a-z]+)?\.db", f.name)]
        out.append(Item("inputs", sp.root, f"frames and COLMAP databases; `--rerun extract --section {sec.name}` "
                                           "makes them again", frames + dbs))

    # never a video, photo folder or imported model of the project, wherever the user keeps it, nor a folder that
    # project.yaml names (external poses, settings that point into an old result)
    text = project.config_path.read_text(encoding="utf-8")
    keep = []
    for sec in project.cfg.sections:
        keep += [_source(sec, project.root), getattr(sec, "import_model", None)]
    keep = [(project.root / str(k).replace("{section}", s.name)).resolve() for k in keep if k
            for s in project.cfg.sections]
    root = project.root.resolve()
    for it in out:
        it.targets = [t for t in it.targets if t.parent.resolve().is_relative_to(root)
                      and not (it.kind == "old" and t.name in text)
                      and not any(k == t.resolve() or k.is_relative_to(t.resolve()) or t.resolve().is_relative_to(k)
                                  for k in keep)]
    return [it for it in out if it.targets]


def remove(items: list[Item]) -> list[str]:
    """Deletes the items' targets; links are removed, never what they point to. Returns what could not be removed."""
    bad = []
    for it in items:
        for t in it.targets:
            try:
                if is_dir_link(t) and not t.is_symlink():
                    os.rmdir(t)                          # Windows junction
                elif t.is_dir() and not t.is_symlink():
                    rmtree_force(t)
                else:
                    t.unlink(missing_ok=True)
            except OSError as e:
                bad.append(f"{t}: {e}")
    return bad
