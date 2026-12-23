"""Write a 3DGS PLY as .spz (Niantic's compressed splat format, about a tenth of the PLY size). Lossy.

Format: https://github.com/nianticlabs/spz (MIT), version 3: one gzip stream, so the standard library is enough
(version 4 needs zstd). Written here instead of using a package because there is no official spz wheel on PyPI.
The byte layout and rounding follow the official encoder; tests/test_spz.py compares with its output.

Axes: SPZ is y-up (right, up, back). The building PLY is z-up, so it is rotated (positions, rotations and SH) and
stands upright in a viewer that follows the format.
"""
from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np

from . import plyio
from .fsutil import replace_retry

MAGIC, VERSION, FRACTION_BITS = 0x5053474E, 3, 12
MAX_COORD = (2 ** 23 - 1) / 2 ** FRACTION_BITS      # 24-bit fixed point: just under 2048 m
OLD_READER_LIMIT = 10_000_000       # readers built on the spz library from before 2026-04 refuse more splats than this
TO_Y_UP = {                         # up axis of the PLY -> rotation into SPZ axes
    "z": np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]]),
    "-y": np.diag([1.0, -1.0, -1.0, 1.0]),
    "y": np.eye(4),
}


def _round(x: np.ndarray) -> np.ndarray:
    return np.trunc(x + np.copysign(0.5, x))        # half away from zero, like C++ std::round


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(_round(x), 0, 255).astype(np.uint8)


def _cols(d: np.ndarray, names: list[str]) -> np.ndarray:
    return np.stack([d[k] for k in names], 1).astype(np.float64)


def _pack_quat(wxyz: np.ndarray) -> np.ndarray:
    """Smallest three: 2 bits for the index of the largest component, then sign + 9 bits for each other one."""
    n = np.linalg.norm(wxyz, axis=1, keepdims=True)
    q = np.where(n > 1e-12, wxyz / np.maximum(n, 1e-12), [1.0, 0, 0, 0])[:, [1, 2, 3, 0]]      # -> x, y, z, w
    big = np.argmax(np.abs(q), 1)
    neg = q[np.arange(len(q)), big] < 0
    comp = big.astype(np.uint32)
    for i in range(4):
        mag = np.minimum(511 * np.abs(q[:, i]) * np.sqrt(2) + 0.5, 511).astype(np.uint32)
        sign = ((q[:, i] < 0) ^ neg).astype(np.uint32)
        comp = np.where(big == i, comp, (comp << 10) | (sign << 9) | mag).astype(np.uint32)
    return comp.astype("<u4").view(np.uint8).reshape(-1, 4)


def _pack(d: np.ndarray, degree: int) -> list[np.ndarray]:
    """Rows of a 3DGS structured array -> the SPZ streams, in file order, one row per splat."""
    pos = _round(_cols(d, ["x", "y", "z"]) * 2 ** FRACTION_BITS).astype("<i4")
    alpha = 255.0 / (1.0 + np.exp(-np.clip(d["opacity"].astype(np.float64), -60, 60)))
    out = [pos.view(np.uint8).reshape(-1, 3, 4)[:, :, :3].reshape(-1, 9), _u8(alpha)[:, None],
           _u8(_cols(d, [f"f_dc_{i}" for i in range(3)]) * (0.15 * 255) + 127.5),
           _u8((_cols(d, [f"scale_{i}" for i in range(3)]) + 10) * 16),
           _pack_quat(_cols(d, [f"rot_{i}" for i in range(4)]))]
    K = (degree + 1) ** 2 - 1
    if K:                                           # PLY groups by colour channel, SPZ by coefficient
        sh = _round(_cols(d, [f"f_rest_{c * K + k}" for k in range(K) for c in range(3)]) * 128) + 128
        bucket = np.where(np.arange(3 * K) < 9, 8, 16)            # 5 bits for degree 1, 4 bits above
        out.append(np.clip((sh + bucket // 2) // bucket * bucket, 0, 255).astype(np.uint8))
    return out


def write(ply: str | Path, out: str | Path, up: str = "z", chunk_rows: int = 1 << 20) -> dict:
    """PLY -> SPZ. up = up axis of the PLY ("z", "-y", "y"). Splats with NaN/inf values or beyond the format's
    +-2048 m are left out. Returns {"count", "dropped", "degree", "ply_bytes", "spz_bytes"}."""
    ply, out, M = Path(ply), Path(out), TO_Y_UP[up]
    h = plyio.read_header(ply)
    plyio.check_required(h.names, str(ply))
    degree = plyio.sh_degree(h.names)
    if degree > 3:
        raise plyio.PlyError(f"{ply}: SH degree {degree}; 0-3 are supported")
    blocks = []
    for _, rows in plyio._read_blocks(ply, h, chunk_rows):
        ok = plyio.finite_rows(rows)
        for k in h.names:
            if k.startswith(("f_dc_", "f_rest_")):
                ok &= np.isfinite(rows[k])
        for k in "xyz":
            ok &= np.abs(rows[k]) < MAX_COORD
        if ok.any():
            blocks.append(_pack(plyio.transform(plyio.GaussianPly(rows[ok]), M, inplace=True).data, degree))
    count = sum(len(b[0]) for b in blocks)
    if not count:
        raise plyio.PlyError(f"{ply}: no usable splats")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as f:
            f.write(struct.pack("<IIIBBBB", MAGIC, VERSION, count, degree, FRACTION_BITS, 0, 0))
            for stream in zip(*blocks):
                for part in stream:
                    f.write(np.ascontiguousarray(part).data)
        replace_retry(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"count": count, "dropped": h.count - count, "degree": degree,
            "ply_bytes": ply.stat().st_size, "spz_bytes": out.stat().st_size}


def thin(ply: Path, out: Path, keep: int, exe: str, log_file: Path | None = None) -> Path:
    """Merge neighbouring splats until `keep` % are left, with PlayCanvas SplatTransform (the program export-web uses). It
    needs no images or GPU and puts more of the cut where splats repeat each other (experiments/fewer_splats)."""
    from .colmap import runner
    r = runner.run([exe, "--no-tty", "-w", "-g", "cpu", "--ply-logit-opacity", ply, "--filter-nan",
                    "--decimate-adaptive", f"{keep}%", out], log_file=log_file)
    if not r.ok or not out.exists():
        raise RuntimeError("splat-transform failed" + (f" (log: {log_file})" if log_file else ""))
    return out


def building_up(layout_json: Path) -> str:
    """Up axis of the building PLY: z, except a lone section that merge could not level (source "single"), which
    keeps COLMAP's y-down axes."""
    try:
        secs = json.loads(layout_json.read_text(encoding="utf-8")).get("sections", {})
        lone = len(secs) == 1 and str(next(iter(secs.values())).get("source", "")).startswith("single")
    except (OSError, ValueError, AttributeError):
        return "z"
    return "-y" if lone else "z"
