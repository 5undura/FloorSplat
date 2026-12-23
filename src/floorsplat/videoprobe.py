"""Open a video once to see whether it can be read, without OpenCV / FFmpeg printing to the console.

A file named .mp4 that is not a video made FFmpeg print "moov atom not found" every time it was opened (check,
estimate, extract). OPENCV_FFMPEG_LOGLEVEL is read when a capture is opened, so setting it here (unless the user set
it) is enough, also after cv2 was imported.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


def quiet_opencv() -> None:
    """Hide FFmpeg's demuxer messages and OpenCV's info/warning lines (a user-set value is kept)."""
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")      # AV_LOG_QUIET
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def frame_count(path: str | Path) -> int:
    """Frames in the video (header count, or 1 if only a first frame could be read); 0 = not a readable video."""
    quiet_opencv()
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 0:
            return n
        ok, _ = cap.read()
        return 1 if ok else 0
    except Exception:  # noqa: BLE001 - a broken file must read as "not a video", not crash check
        return 0
    finally:
        cap.release()


NOT_A_VIDEO = "not a readable video (no frames could be read; check that the file plays)"


HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ / HDR10"}
HDR_NOTE = ("warning: HDR video ({kind}): colors may look washed out in the frames and the splat (no tone mapping "
            "is done). Record in SDR, or convert to SDR first (e.g. ffmpeg with zscale/tonemap)")
HLG_CONVERTED = ("note: HDR video (HLG): read as SDR colors. Anything brighter than white (lamps, windows) is cut off, so "
                 "record in SDR when you can")
OLD_OPENCV = '. This OpenCV does not convert HDR: pip install -U "opencv-python>=4.13" does'
# One gray 64x64 frame, HEVC 10 bit, HLG / BT.2020 like an iPhone, at the signal of SDR white (75%). mov, zlib, base64
_HLG_CLIP = (
    "eNpjYGAQSSupLCgsUVBgYGBigNAMHOWZKalAWjU3JbEESLP5MU5mFGoAsvg1GNc/+NG4eMHH+e42/d5AIWaZ3Pz8MqBUTm5ZRgoDCmB+ASSUGB"
    "gZQAgBGFFVofMdGPACJiBaUVKUmA1kx5Rkg+1kxmKaEoZOYux1gDtAJTWlpBhIy6TmFJcg6VBC6GVSyE3JTAQygDS6323ATq3/D+boZqTkFIEY"
    "uRk5RWWQwIUDnjCgQL5HYl5KTipQEePp3My8NKC4SFku2FBkZ+rADEoBGlRalKOAbBC3S2JJItwcBpUUiDkyKUWpaUge4IHqA0VLfHFJUg6Q/b"
    "u4pDgFSc3rjLJkQ+RgcnPzDQCHPQg7AKEHkOkBU8Hjk1iWrJCTmVRhZGaKLdIk/oMCohJoqjMjE8jyCWBhuQ8Mf/7++gVMV8wLgPZIODDyMP7/"
    "D1LADFLBDEJyU2dwLgRK6jgxMqLJLFBoZLmZmjbJZ12WkIoQB0gMTHxwWATUwO7CeLBoixIoNrnSMlNzwP4QSs7PKcpLzklm4GQQAmKg04pLwP"
    "EM8yojxJsMMsAgSUYVh2MRoFwVVE4WIZacj6ReBQDNt3Xc")


def color_transfer(path: str | Path, ffprobe: str | None = None) -> str | None:
    """color_transfer of the first video stream via ffprobe (None if ffprobe is missing or says nothing)."""
    import shutil
    import subprocess
    exe = ffprobe or shutil.which("ffprobe")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                            "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    v = (r.stdout or "").strip().splitlines()
    return v[0].strip() if r.returncode == 0 and v and v[0].strip() else None


@lru_cache(maxsize=1)
def reads_hlg() -> bool | None:
    """Does this OpenCV turn HLG into SDR colors? Tried on a tiny clip, as it depends on the FFmpeg inside OpenCV: 4.13 and
    later gave white as 254, 4.10 and 4.12 as 190 (Linux wheels, 12-24). None = the clip could not be read."""
    quiet_opencv()
    import base64
    import tempfile
    import zlib

    import cv2
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            f = Path(d) / "hlg.mov"
            f.write_bytes(zlib.decompress(base64.b64decode(_HLG_CLIP)))
            cap = cv2.VideoCapture(str(f))
            try:
                ok, im = cap.read()
            finally:
                cap.release()
        return bool(im[32, 32].mean() > 235) if ok else None
    except Exception:  # noqa: BLE001 - only decides which note is shown
        return None


def hdr_note(path: str | Path, ffprobe: str | None = None) -> str | None:
    """Warning line for HLG / PQ (HDR) video, else None."""
    kind = HDR_TRANSFERS.get((color_transfer(path, ffprobe) or "").lower())
    if not kind:
        return None
    if kind == "HLG":
        good = reads_hlg()
        if good:
            return HLG_CONVERTED
        if good is False:
            return HDR_NOTE.format(kind=kind) + OLD_OPENCV
    return HDR_NOTE.format(kind=kind)
