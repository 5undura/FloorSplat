"""LingBot-Map (Robbyant) helpers: discovery, checks, run command, version choice (2.0 first, then 1.0).
Used by stages/poses.py, cli init/check and the GUI. LingBot-Map 1.0 (Apache-2.0) specifics: lingbot_v1.py;
tools.lingbot_version picks (auto = 2.0 if its files are there, else 1.0, else neither: register.mode two_pass/COLMAP).

**CC BY-NC 4.0 (non-commercial)**: code and weights. LingBot is not vendored; a separate venv/clone/weights is used.
Actual invocation (experiments/lingbot/README.md sections 3-4, Windows test PC 12-03, 12-04):
  <venv python> <clone>/infer.py --checkpoint <weights>/model_weights.pt --config <weights>/config.json
      --images <frames> --output <new folder> --no-depth [--no-compile]   (no --no-depth with register.lingbot_depth)
  - Windows: flashinfer is Linux-only -> floorsplat/_vendor/flashinfer_shim first on PYTHONPATH (upstream untouched)
  - Windows uses --no-compile (no torch.compile). Inference downloads nothing (campus truststore: install/weights only)
  - LingBot refuses an existing output folder -> always a new folder
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

LICENSE = "CC BY-NC 4.0 (LingBot-Map 2.0, non-commercial)"
VERSIONS = ("auto", "2", "1")        # tools.lingbot_version
WEIGHTS = "model_weights.pt"
CONFIG = "config.json"
INFER = "infer.py"
MIN_WEIGHTS_BYTES = 1 << 30          # actual 4.4 GB. Smaller may mean an incomplete download (warning only)
PROBE_TAG = "FLOORSPLAT_PROBE "
PROBE_TIMEOUT = 180                  # torch import + CUDA init (first run on Windows is slow)
SHIM_VERSION = "0.0-shim"            # flashinfer_shim/flashinfer/__init__.py __version__

# Small probe script: python version, torch/CUDA, GPU, flashinfer (real or shim)
PROBE_CODE = r"""
import json, sys
o = {"python": sys.version.split()[0]}
try:
    import torch
    o["torch"] = torch.__version__
    o["cuda"] = bool(torch.cuda.is_available())
    if o["cuda"]:
        p = torch.cuda.get_device_properties(0)
        o["gpu"] = p.name
        o["gpu_mem_gb"] = round(p.total_memory / 2 ** 30, 1)
        try:
            o["bf16"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            pass
except Exception as e:
    o["torch_error"] = repr(e)[:300]
try:
    import flashinfer
    o["flashinfer"] = str(getattr(flashinfer, "__version__", "?"))
except Exception as e:
    o["flashinfer_error"] = repr(e)[:200]
print("FLOORSPLAT_PROBE " + json.dumps(o))
"""


def shim_dir() -> Path | None:
    """floorsplat/_vendor/flashinfer_shim (package data: in the wheel too). None if missing."""
    d = Path(__file__).resolve().parent / "_vendor" / "flashinfer_shim"
    return d if (d / "flashinfer" / "__init__.py").is_file() else None


def abs_path(v, base: Path | None = None) -> str | None:
    """A tools.lingbot_* path made absolute. LingBot runs with cwd = its repo folder, so a relative path must not be
    left for the child to read against that folder. Relative paths are taken against the project folder (base), like
    section video / photo paths in Project, falling back to the current folder when only that one has it (old
    projects run from their own folder)."""
    if not v:
        return v
    p = Path(str(v)).expanduser()
    if p.is_absolute():
        return str(p)
    if base is not None:
        here = Path(base) / p
        if here.exists() or not p.exists():
            p = here
    return os.path.normpath(os.path.abspath(p))


def resolve(tools, base: Path | None = None) -> dict:
    """tools.lingbot_* -> {python, repo, infer, weights, config, problems}. Empty problems = runnable (files only).
    All four paths come back absolute (relative ones against base = the project folder, see abs_path)."""
    probs: list[str] = []
    py = abs_path(getattr(tools, "lingbot_python", None), base)
    repo = abs_path(getattr(tools, "lingbot_repo", None), base)
    ck = abs_path(getattr(tools, "lingbot_checkpoint", None), base)
    cf = abs_path(getattr(tools, "lingbot_config", None), base)
    if not (py or repo or ck):
        return {"configured": False, "version": 2,
                "problems": ["not configured (tools.lingbot_python, lingbot_repo, lingbot_checkpoint)"]}
    if not py or not Path(py).is_file():
        probs.append(f"python not found: {py} (tools.lingbot_python)")
    infer = Path(repo) / INFER if repo else None
    if infer is None or not infer.is_file():
        probs.append(f"{INFER} not found: {repo} (tools.lingbot_repo = lingbot-map-v2 clone)")
    weights = None
    if ck:
        c = Path(ck)
        weights = c / WEIGHTS if c.is_dir() else c
    if weights is None or not weights.is_file():
        probs.append(f"weights {WEIGHTS} not found: {ck} (tools.lingbot_checkpoint)")
    config = Path(cf) if cf else (weights.parent / CONFIG if weights is not None else None)
    if config is None or not config.is_file():
        probs.append(f"{CONFIG} not found: {config} (tools.lingbot_config or next to weights)")
    return {"configured": True, "version": 2, "python": py, "repo": repo, "infer": str(infer) if infer else None,
            "weights": str(weights) if weights else None, "config": str(config) if config else None,
            "problems": probs}


def version_setting(tools) -> str:
    """tools.lingbot_version as "auto" | "2" | "1" (YAML may give an int)."""
    v = getattr(tools, "lingbot_version", "auto")
    return str(v) if v is not None else "auto"


def select(tools, base: Path | None = None) -> dict:
    """The install the poses stage runs: resolve() (2.0) or lingbot_v1.resolve() (1.0) result with "version".
    tools.lingbot_version 2 / 1: only that one. auto: 2.0 if its files are all there, else 1.0 if its files are, else
    the problems of what is configured (both when both are). "fallback" says why 1.0 was picked under auto. Files only:
    a 2.0 that is installed but fails while running is not swapped for 1.0 (stages/poses.py says 1.0 is there)."""
    from . import lingbot_v1 as v1
    want = version_setting(tools)
    r2 = resolve(tools, base)
    if want == "2":
        return r2
    r1 = v1.resolve(tools, base)
    if want == "1":
        return r1
    if r2["configured"] and not r2["problems"]:
        return r2
    if r1["configured"] and not r1["problems"]:
        why = "; ".join(r2["problems"]) if r2["configured"] else "2.0 not configured"
        return {**r1, "fallback": f"LingBot-Map 2.0 unavailable ({why}): using LingBot-Map 1.0"}
    if r2["configured"] and r1["configured"]:
        return {**r2, "problems": [f"2.0: {x}" for x in r2["problems"]] + [f"1.0: {x}" for x in r1["problems"]]}
    if r1["configured"]:
        return r1
    if r2["configured"]:
        return r2
    return {"configured": False, "version": 2,
            "problems": ["not configured (tools.lingbot_python, lingbot_repo, lingbot_checkpoint for LingBot-Map 2.0, "
                         "or tools.lingbot1_python, lingbot1_repo, lingbot1_checkpoint for 1.0)"]}


def other_installed(tools, base: Path | None, version: int) -> bool:
    """Whether the other LingBot version's files are all there (for messages after a failed run)."""
    from . import lingbot_v1 as v1
    r = v1.resolve(tools, base) if version == 2 else resolve(tools, base)
    return bool(r["configured"] and not r["problems"])


def license_of(version: int) -> str:
    from . import lingbot_v1 as v1
    return v1.LICENSE if version == 1 else LICENSE


def python_field(version: int) -> str:
    """The tools key holding the python a version runs (GUI unsafe_python check)."""
    return "lingbot1_python" if version == 1 else "lingbot_python"


def default_compile(cfg_value: bool | None) -> bool:
    """Whether to use torch.compile. null = auto: off on Windows."""
    return (os.name != "nt") if cfg_value is None else bool(cfg_value)


LOW_MEM_GB = 15                      # register.lingbot_low_memory auto: on below this (16 GB cards report 16)


def low_memory(cfg_value: bool | None) -> bool:
    """register.lingbot_low_memory. null = auto: on for a GPU under LOW_MEM_GB, off when its memory is unknown."""
    if cfg_value is not None:
        return bool(cfg_value)
    from .gpu import detect_vram_gb
    gb = detect_vram_gb()
    return gb is not None and gb < LOW_MEM_GB


def portrait_wh(rc, frame: Path | None) -> list[int] | None:
    """register.lingbot_portrait_wh when `frame` (the section's first image) is taller than wide and lingbot_args do not
    set a size; else None (LingBot's own input size). Reads the file header only: GUI status polls come here."""
    if not rc.lingbot_portrait_wh or frame is None \
            or any(str(a).split("=")[0] in ("--width", "--height") for a in rc.lingbot_args):
        return None
    from .space.image_import import image_header_size
    try:
        with open(frame, "rb") as f:
            wh = image_header_size(f.read(256 * 1024))
    except OSError:
        return None
    return list(rc.lingbot_portrait_wh) if wh and wh[1] > wh[0] else None


def wrapped(cmd: list[str], low: bool, chunk=()) -> list[str]:
    """command() through lingbot_run.py when the low memory mode or chunks are on; otherwise unchanged."""
    if not low and not chunk:
        return cmd
    opts = (["--low-memory"] if low else []) + (["--chunk", f"{chunk[0]},{chunk[1]}"] if chunk else [])
    return [cmd[0], str(Path(__file__).resolve().parent / "lingbot_run.py"), *opts, *cmd[1:]]


def command(r: dict, frames: Path, out: Path, compile_: bool, extra=(), depth: bool = False) -> list[str]:
    """depth=False -> --no-depth (as before). True omits it so LingBot's default (--depth, BooleanOptionalAction,
    on) also outputs depth (register.lingbot_depth; see lingbot_map2/utils/cli.py). The output npz then also has
    depth [N,h,w,1] and depth_conf [N,h,w])."""
    cmd = [r["python"], r["infer"], "--checkpoint", r["weights"], "--config", r["config"],
           "--images", str(frames), "--output", str(out)]
    if not depth:
        cmd.append("--no-depth")
    if not compile_:
        cmd.append("--no-compile")
    return cmd + [str(a) for a in extra]


def env_with(shim: Path | None, base: dict | None = None) -> dict:
    """Run env: shim first on PYTHONPATH if present. PYTHONUNBUFFERED for live logs; utf-8 for non-ASCII logs."""
    env = dict(os.environ if base is None else base)
    if shim is not None:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(shim) + (os.pathsep + old if old else "")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def parse_probe(text: str) -> dict | None:
    """Last 'FLOORSPLAT_PROBE {json}' line in probe output. None if missing or malformed."""
    for line in reversed((text or "").splitlines()):
        i = line.find(PROBE_TAG)
        if i >= 0:
            try:
                d = json.loads(line[i + len(PROBE_TAG):])
            except ValueError:
                return None
            return d if isinstance(d, dict) else None
    return None


def probe(python: str, shim: Path | None = None, timeout: float = PROBE_TIMEOUT, extra: str = "") -> dict:
    """Run PROBE_CODE with the LingBot python (runner.run; tests can fake it). {"error": ...} if unreadable.
    extra: more checks run before the result line (lingbot_v1.PROBE_EXTRA)."""
    from .colmap import runner
    code = PROBE_CODE.replace('print("FLOORSPLAT_PROBE "', extra + '\nprint("FLOORSPLAT_PROBE "') if extra else PROBE_CODE
    r = runner.run([python, "-c", code], timeout=timeout, env=env_with(shim))
    d = parse_probe(r.text)
    if d is None:
        last = " / ".join(x for x in r.tail[-3:] if x.strip())
        return {"error": f"probe failed (exit code {r.code}): {last[:300]}"}
    return d


def needs_shim(python: str) -> bool:
    """Whether the flashinfer shim is needed: always on Windows, else if real flashinfer fails to import there."""
    if os.name == "nt":
        return True
    d = probe(python, None)
    return not d.get("flashinfer") or d.get("flashinfer") == SHIM_VERSION


def unsafe_python(python: str | None, project_root: Path | None) -> str | None:
    """Why the GUI should not run tools.lingbot_python from a project it opened (P18-2), else None: a relative path
    (resolved against wherever the server runs), a network (UNC) path, or a file inside the project folder (it came
    with the project, so whoever made the project chose what runs)."""
    if not python:
        return None
    s = str(python)
    from pathlib import PureWindowsPath
    drive = PureWindowsPath(s).drive
    local_long = re.match(r"^[\\/]{2}[?.][\\/][A-Za-z]:", s)       # \\?\C:\... = local long path
    if (s[:2] in ("\\\\", "//", "\\/", "/\\") or drive[:2] in ("\\\\", "//")) and not local_long:
        return f"tools.lingbot_python is a network path ({s}); copy LingBot to this PC"
    p = Path(s)
    if not p.is_absolute():
        return f"tools.lingbot_python is a relative path ({s}); use the full path"
    if project_root is not None:
        try:
            p.resolve().relative_to(Path(project_root).resolve())
            return (f"tools.lingbot_python is inside the project folder ({s}); a program shipped with a project is "
                    "not run from the GUI. Point it at your own LingBot install")
        except ValueError:
            pass
    return None


def check(tools, run_probe: bool = True, base: Path | None = None) -> dict:
    """For floorsplat check and the GUI. Returns {ok, configured, problems, warnings, probe, summary, license, ...}.
    ok = all files present and (with run_probe) torch+CUDA works and flashinfer (real or shim) is available.
    base: project folder for relative tools.lingbot_* paths (resolve). Checks the install select() picks (2.0 or 1.0):
    version, license, and fallback (why 1.0 under tools.lingbot_version auto) are in the result."""
    from . import lingbot_v1 as v1
    r = select(tools, base)
    ver = r.get("version", 2)
    out = {"ok": False, "configured": r["configured"], "problems": list(r["problems"]), "warnings": [],
           "probe": None, "license": license_of(ver), "version": ver, "setting": version_setting(tools),
           "paths": {k: r.get(k) for k in ("python", "repo", "weights", "config") if k != "config" or ver == 2}}
    if r.get("fallback"):
        out["fallback"] = r["fallback"]
    if not r["configured"]:
        out["summary"] = "not configured"
        return out
    w = r.get("weights")
    if w and Path(w).is_file():
        size = Path(w).stat().st_size
        out["weights_gb"] = round(size / 1e9, 2)
        if size < (v1.MIN_WEIGHTS_BYTES if ver == 1 else MIN_WEIGHTS_BYTES):
            out["warnings"].append(f"weights are {size / 1e9:.2f} GB (expected ~{4.6 if ver == 1 else 4.4} GB): "
                                   "download may be incomplete")
    shim = shim_dir() if ver == 2 else None
    out["shim"] = str(shim) if shim else None
    if run_probe and r.get("python") and Path(r["python"]).is_file():
        d = probe(r["python"], None, extra=v1.PROBE_EXTRA if ver == 1 else "")
        out["probe"] = d
        if d.get("error"):
            out["problems"].append(d["error"])
        else:
            if d.get("torch_error") or not d.get("torch"):
                out["problems"].append(f"torch import failed: {d.get('torch_error', '')}")
            elif not d.get("cuda"):
                out["problems"].append(f"torch {d['torch']}: CUDA unavailable (need CUDA build, e.g. cu128)")
            real_fi = d.get("flashinfer") and d.get("flashinfer") != SHIM_VERSION
            if ver == 1:
                if d.get("lingbot_map_error"):
                    out["problems"].append("lingbot_map does not import in this python (pip install -e . in the "
                                           f"lingbot-map clone): {d['lingbot_map_error']}")
                if d.get("viser_error"):
                    out["problems"].append("viser missing: batch_demo.py imports lingbot_map.vis (pip install -e "
                                           "\".[vis]\" in the lingbot-map clone)")
                if d.get("torchvision_error"):      # imported by lingbot_map/utils/load_fn.py, not in its pyproject.toml
                    out["problems"].append("torchvision does not import in this python: batch_demo.py needs it and the "
                                           "clone's pyproject.toml does not install it (pip install the build matching "
                                           f"torch {d.get('torch')}): {d['torchvision_error']}")
                out["flashinfer"] = "real" if real_fi and os.name != "nt" else "sdpa"
            else:
                if not real_fi and shim is None:
                    out["problems"].append("neither flashinfer nor shim (floorsplat/_vendor/flashinfer_shim) found")
                out["flashinfer"] = "real" if real_fi and os.name != "nt" else "shim"
            if ver == 1 and d.get("gpu_mem_gb") and d["gpu_mem_gb"] < v1.DEFAULT_MEM_GB:
                out["warnings"].append(
                    f"GPU memory {d['gpu_mem_gb']} GB: LingBot-Map 1.0 used about 18 GB with its defaults and 11 GB with "
                    f"register.lingbot_args: {v1.LOW_MEMORY_ARGS} (less accurate poses; docs/LINGBOT_V1.md)"
                    + ("; loading its weights alone takes about 9 GB, so this GPU is probably too small"
                       if d["gpu_mem_gb"] < v1.LOAD_MEM_GB else ""))
            elif ver != 1 and d.get("gpu_mem_gb") and d["gpu_mem_gb"] < 12:
                out["warnings"].append(f"GPU memory {d['gpu_mem_gb']} GB: may be short for 1,100 images "
                                       "unless register.lingbot_low_memory is on (the default on a GPU this size; "
                                       "1,100 images then took 20 min on an RTX 3060 Ti 8 GB)")
    elif not run_probe:
        out["warnings"].append("torch/CUDA not checked")
    out["ok"] = not out["problems"]
    out["summary"] = _summary(out)
    return out


def _summary(c: dict) -> str:
    if not c["configured"]:
        return "not configured"
    if c["problems"]:
        return "unusable: " + "; ".join(c["problems"])
    d = c.get("probe") or {}
    bits = [f"LingBot-Map {'1.0' if c.get('version') == 1 else '2.0'}"]
    if d.get("torch"):
        bits.append(f"torch {d['torch']}")
    if d.get("gpu"):
        bits.append(f"{d['gpu']} {d.get('gpu_mem_gb', '?')} GB")
    if c.get("weights_gb") is not None:
        bits.append(f"weights {c['weights_gb']} GB")
    if c.get("flashinfer"):
        bits.append(f"flashinfer {c['flashinfer']}")
    return "available" + (f" ({', '.join(bits)})" if bits else "")


# ---------------- discovery (floorsplat init, GUI new project) ----------------
def default_roots(env: dict | None = None) -> list[Path]:
    """Common install locations searched for LingBot-Map: <system drive>/3DGS/lingbot and <system drive>/tools/lingbot
    (Windows), ~/lingbot, ~/3DGS/lingbot. The 3DGS ones are kept for existing installs."""
    explicit = env is not None   # a given env is used as is (tests pass {"PATH": ""}: no real C:/tools)
    env = os.environ if env is None else env
    out = []
    if env.get("SystemDrive") or (os.name == "nt" and not explicit):
        drive = env.get("SystemDrive", "C:")
        out += [Path(drive + "/3DGS/lingbot"), Path(drive + "/tools/lingbot")]
    home = env.get("USERPROFILE") or env.get("HOME")
    if home:
        out += [Path(home) / "lingbot", Path(home) / "3DGS" / "lingbot"]
    return out


def _venv_python(root: Path) -> Path | None:
    for v in (".venv", "venv"):
        for rel in ("Scripts/python.exe", "bin/python"):
            p = root / v / rel
            if p.is_file():
                return p
    return None


def _is_repo(d: Path) -> bool:
    return (d / INFER).is_file() and ((d / "lingbot_map2").is_dir() or (d / "download_model.py").is_file())


def _is_repo_v1(d: Path) -> bool:
    from . import lingbot_v1 as v1
    return v1.is_repo(d)


def _other_clone_next_to(repo: Path, other) -> bool:
    """Whether the folder holding this clone also holds a clone of the other LingBot version (then a venv in that
    folder is not taken for either: it would be one install's venv given to the other)."""
    try:
        return any(d.is_dir() and d != repo and other(d) for d in repo.parent.iterdir())
    except OSError:
        return False


def _weights_dir(d: Path) -> Path | None:
    """d/checkpoints/<name> holding model_weights.pt (base-streaming first). None if none."""
    ck = d / "checkpoints"
    if not ck.is_dir():
        return None
    try:
        dirs = sorted((x for x in ck.iterdir() if (x / WEIGHTS).is_file()),
                      key=lambda x: (x.name != "base-streaming", x.name))
    except OSError:
        return None
    return dirs[0] if dirs else None


def _install(repo: Path) -> dict[str, str | None]:
    """One LingBot install anchored on a folder passing _is_repo: its venv and weights inside the clone first, then
    next to it (same parent folder). Nothing from any other folder."""
    py = _venv_python(repo) or (None if _other_clone_next_to(repo, _is_repo_v1) else _venv_python(repo.parent))
    ck = _weights_dir(repo) or _weights_dir(repo.parent)
    return {"lingbot_python": str(py) if py else None, "lingbot_repo": str(repo),
            "lingbot_checkpoint": str(ck) if ck else None}


def _install_v1(repo: Path) -> dict[str, str | None]:
    """A LingBot-Map 1.0 install anchored on its clone (same rules as _install): venv inside the clone, else next to
    it unless a 2.0 clone shares that folder; weights lingbot-map.pt in the clone, its checkpoints/ or next to it."""
    from . import lingbot_v1 as v1
    py = _venv_python(repo) or (None if _other_clone_next_to(repo, _is_repo) else _venv_python(repo.parent))
    ck = v1.weights_in(repo) or v1.weights_in(repo.parent)
    return {"lingbot1_python": str(py) if py else None, "lingbot1_repo": str(repo),
            "lingbot1_checkpoint": str(ck) if ck else None}


def discover(roots=(), env: dict | None = None, version: int = 2) -> dict[str, str | None]:
    """{lingbot_python, lingbot_repo, lingbot_checkpoint} of one install (None where missing). roots are lingbot
    folders or their parents (lingbot* subfolders are checked too). Each clone found (a folder passing _is_repo, or
    one directly below a searched folder) is one candidate with its own venv and weights (_install); the first one
    that has all three wins, else the one with the most. Keys from different installs are never mixed, and a venv
    that does not sit inside or next to a clone is not taken. version 1: LingBot-Map 1.0 clones (lingbot_v1.is_repo),
    keys lingbot1_python, lingbot1_repo, lingbot1_checkpoint."""
    pre = "lingbot1_" if version == 1 else "lingbot_"
    is_repo, install = (_is_repo_v1, _install_v1) if version == 1 else (_is_repo, _install)
    found: dict[str, str | None] = {pre + "python": None, pre + "repo": None, pre + "checkpoint": None}
    cands: list[Path] = []
    for r in [*map(Path, roots), *default_roots(env)]:
        if not r.is_dir():
            continue
        cands.append(r)
        try:
            cands += sorted(d for d in r.iterdir() if d.is_dir() and re.match(r"(?i)lingbot", d.name))
        except OSError:
            pass
    best, best_n, seen = None, 0, set()
    for r in cands:
        try:
            subs = [r] + sorted(d for d in r.iterdir() if d.is_dir())
        except OSError:
            subs = [r]
        for d in subs:
            key = os.path.normcase(str(d.resolve())) if d.exists() else str(d)
            if key in seen or not is_repo(d):
                continue
            seen.add(key)
            inst = install(d)
            n = sum(1 for v in inst.values() if v)
            if n == 3:
                return inst
            if n > best_n:
                best, best_n = inst, n
    return best or found


def add_to_yaml(text: str, found: dict, anchor: str = "  lichtfeld:") -> str:
    """Insert found lingbot_* lines into the tools block of project.yaml text (after the anchor line).
    Unchanged if none found."""
    from .tools_detect import yaml_path
    add = [f"  {k}: {yaml_path(v)}" for k, v in found.items() if v]
    if not add:
        return text
    v1 = any(k.startswith("lingbot1_") for k in found)
    add[0] += ("   # LingBot-Map 1.0 (Apache-2.0), used if 2.0 is missing. Only with register.mode: external" if v1 else
               "   # LingBot-Map 2.0 (CC BY-NC 4.0 non-commercial). Used only with register.mode: external")
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.startswith(anchor)), None)
    if i is None:
        return text
    lines[i + 1:i + 1] = add
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
