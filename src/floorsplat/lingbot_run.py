"""Run LingBot-Map 2.0's infer.py with less GPU memory and / or in chunks. Started by the poses stage with the LingBot
python, as a script (numpy and LingBot's own packages only; floorsplat is not installed there):

  <venv python> lingbot_run.py [--low-memory] [--chunk LENGTH,OVERLAP] <clone>/infer.py <infer.py options>

The clone is not changed. Both use what LingBot already has and infer.py does not offer as options:
--low-memory  load_model(backbone_bf16=True) and create_stream(offload_kv=True), as LingBot's demo.py --low-vram: backbone
              weights in BF16, the memory of earlier images kept in RAM. On an RTX 3060 Ti (8 GB), 120 images took 146 s
              instead of 699 s and the poses were the same (rotation within 0.04 deg). A clone without them runs as before.
--chunk       infer.py keeps only every ceil(N/320)-th image in long-term memory. In chunks every image is kept: each
              stream takes LENGTH images, the next one starts with the last OVERLAP of them again and is fitted to
              their poses (size, turn, place). Errors add up from chunk to chunk; there is no loop correction.
"""
from __future__ import annotations

import functools
import inspect
import os
import runpy
import sys

import numpy as np


def fit_overlap(new: np.ndarray, old: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) that takes the overlap images' poses in the new chunk (n,4,4 c2w) onto their poses so far."""
    U, _, Vt = np.linalg.svd((old[:, :3, :3] @ new[:, :3, :3].transpose(0, 2, 1)).sum(0))
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    i, j = np.triu_indices(len(new), 1)
    a, b = (np.linalg.norm(P[i, :3, 3] - P[j, :3, 3], axis=1) for P in (new, old))
    ok = a > max(0.3 * float(np.median(a)), 1e-9)          # the far pairs: their distance ratio is steadiest
    s = float(np.median(b[ok] / a[ok])) if ok.any() else 1.0
    if not np.isfinite(s) or s <= 0:
        s = 1.0
    return s, R, np.median(old[:, :3, 3] - s * new[:, :3, 3] @ R.T, axis=0)


def moved(P: np.ndarray, T) -> np.ndarray:
    s, R, t = T
    P = np.array(P, float)
    P[:, :3, 3] = s * P[:, :3, 3] @ R.T + t
    P[:, :3, :3] = R @ P[:, :3, :3]
    return P


class ChunkStream:
    """Looks like LingBot's stream (with, online(path, persistent=...)), but starts a new one every `length` images."""

    def __init__(self, make, length: int, overlap: int):
        self.make, self.length, self.overlap = make, length, overlap
        self.images: list = []
        self.poses: list[np.ndarray] = []
        self.T = (1.0, np.eye(3), np.zeros(3))
        self.stream = None

    def _open(self) -> None:
        self.stream = self.make()
        self.stream.__enter__()
        self.n = 0

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc):
        s, self.stream = self.stream, None
        return s.__exit__(*exc) if s is not None else None

    def _put(self, image):
        self.n += 1
        return self.stream.online(image, persistent=True)

    def _next_chunk(self) -> None:
        self.__exit__(None, None, None)
        self._open()
        got = [self._put(x) for x in self.images[-self.overlap:]]
        new = np.concatenate([np.asarray(p["poses_c2w"], float) for p in got if p is not None])
        old = np.array(self.poses[-self.overlap:])
        self.T = fit_overlap(new, old)
        gap = np.linalg.norm(moved(new, self.T)[:, :3, 3] - old[:, :3, 3], axis=1)
        step = float(np.median(np.linalg.norm(np.diff(old[:, :3, 3], axis=0), axis=1)))
        print(f"chunk joined at image {len(self.poses)}: size x{self.T[0]:.3f}, overlap off by {np.median(gap):.4f} "
              f"(one step is {step:.4f})", flush=True)

    def online(self, image, persistent=True):
        if self.n >= self.length:
            self._next_chunk()
        self.images.append(image)
        p = self._put(image)
        if p is None:
            return None
        p = dict(p)
        P = moved(p["poses_c2w"], self.T)
        self.poses += list(P)
        p["poses_c2w"] = P.astype(np.float32)
        p.pop("pose_enc", None)                            # still in the chunk's own coordinates
        if p.get("depth") is not None:
            p["depth"] = p["depth"] * self.T[0]            # same scale as the positions
        return p


def patch(low_memory: bool, chunk: tuple[int, int] | None) -> None:
    try:
        from lingbot_map2.models import gcr_stream
        from lingbot_map2.utils import cli
    except ImportError as e:
        if chunk:
            sys.exit(f"register.lingbot_chunk does not work with this LingBot clone: {e}")
        print(f"note: running without the low memory mode ({e})", flush=True)
        return
    make = gcr_stream.GCRStream.create_stream
    if low_memory:
        if "backbone_bf16" in inspect.signature(cli.load_model).parameters \
                and "offload_kv" in inspect.signature(make).parameters:
            cli.load_model = functools.partial(cli.load_model, backbone_bf16=True)
            plain = make

            def make(self, *a, **k):
                return plain(self, *a, **{"offload_kv": True, **k})
            print("low GPU memory mode: BF16 backbone, earlier images kept in RAM", flush=True)
        else:
            print("note: this LingBot clone has no backbone_bf16 / offload_kv: running without the low memory mode",
                  flush=True)
    if chunk:
        single = make

        def make(self, *a, **k):
            return ChunkStream(lambda: single(self, *a, **k), *chunk)
    gcr_stream.GCRStream.create_stream = make


def main(argv: list[str]) -> None:
    low, chunk = False, None
    while argv and argv[0].startswith("--"):
        if argv[0] == "--low-memory":
            low, argv = True, argv[1:]
        elif argv[0] == "--chunk":
            chunk, argv = tuple(int(x) for x in argv[1].split(",")), argv[2:]
        else:
            sys.exit(f"lingbot_run.py: unknown option {argv[0]}")
    infer = argv[0]
    # the folder of this script (floorsplat's modules) must not hide LingBot's; infer.py sees its own folder first
    sys.path[0] = os.path.dirname(os.path.abspath(infer))
    patch(low, chunk)
    sys.argv = argv
    runpy.run_path(infer, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
