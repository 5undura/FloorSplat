# Troubleshooting

Logs are in `<project>/logs/<section>_<stage>.log` and `logs/project_<stage>.log`. For a Python error, run the
same command with `--debug` to get the full traceback, and include it when you open an issue.

## Install and tools

| Symptom | Fix |
|---|---|
| `colmap: not found` / `brush: not found` after `init` | Put the path in `project.yaml` under `tools:`, or run `floorsplat init <folder> --search <tools folder>` / set `FLOORSPLAT_TOOLS` (folders separated by `;` on Windows, `:` elsewhere). Linux names searched: `colmap`, `brush_app`. |
| `check` says COLMAP version is not 4.2.1 | Other versions may name options differently. Use 4.2.1 if a stage fails with an unknown-option error. |
| `check` says Brush version is not 0.3.0 / `missing options` | Brush renamed options after 0.3.0 (e.g. `--total-steps`). Use the 0.3.0 release. |
| `python` opens the Microsoft Store (Windows) | Settings → Apps → App execution aliases → turn off python. Or install from python.org with "Add to PATH". |
| `pip install -e .` fails offline (cannot fetch setuptools) | Install the build tools first while online: `pip install "setuptools>=77" wheel`, then `pip install --no-build-isolation -e .` (in the package folder, the one with `pyproject.toml`). |
| `ImportError: libGL.so.1: cannot open shared object file` (Linux, often a headless server) | opencv-python needs the system OpenGL library: `sudo apt install libgl1`. Without admin rights, replace it with the headless build in the same environment: `pip uninstall opencv-python` then `pip install opencv-python-headless`. |
| Paths with non-English characters fail | Use an English-only project path (COLMAP and some tools still mishandle them on Windows). |

## Before / during the run

| Symptom | Fix |
|---|---|
| `not run: this project's program paths are not confirmed on this PC` (exit 2), or `check` says `found (not run: project not trusted)` | The project was made on another PC or its tool paths changed. Read the listed paths; if you trust them, run `floorsplat check <project> --trust` (or `floorsplat run <project> --trust`, or answer y in a terminal). A `WARNING: … inside the project folder you received` line means the program came with the folder: point `tools:` at your own install unless you trust whoever sent it. |
| `not enough disk` before the run starts | Free space or move the project. The estimate includes ~4.5 GB per 1,000 images for link. `floorsplat clean <project>` lists what earlier runs left that can go. `--no-disk-check` skips the check. |
| A stage stopped (crash, Ctrl+C, power) | Run the same command again. Finished stages are skipped; link resumes where it stopped. |
| Registration takes many hours | Normal with COLMAP (3–4 h per 1,000 images on an RTX 5090). Keep `extract.max_frames` at 1,100. Fewer frames per section is faster. |
| register log: `warning: pass 2 result looks folded (…). problem spans: …` (with `fold check: …` lines above it); web UI notice `<section>: frames <range> misaligned. Add a checkpoint there.` | That stretch of video folded onto another place (only checked with a floor plan and route). In the web UI use **Show the range**, add a checkpoint on the route there, then **Re-align section**; or re-film that part more slowly. |
| diagnose log: `warning: the section may be bent: vertical edges turn by … deg along the video, near <image>` | Door frames and wall corners do not stay vertical, so part of the section is probably tilted against the rest. Look at it in a viewer. Without a plan, register has already mapped it again up to 2 times (`register.bend_retries`) and found nothing better: film that spot more slowly. With a plan and route, run `floorsplat run <folder> --section <name> --rerun register` (it often comes out straight) or set `bend_retries: 2`. A leaning wall gives the same warning. |
| diagnose log: `warning: a part of the section is probably in the wrong place, from <image> on …` | Images filmed right after each other say the camera turned differently than the model does: the rest of the video was probably laid on a place that looks the same. Look at it in a viewer. Without a plan, register has already mapped it again up to 2 times (`register.bend_retries`). Film that spot again more slowly, or split the video there into two sections. |
| diagnose log: `warning: nothing holds the section together at <image> -> <image> …` | The images before and after that place share no matches, often after a fast turn past a bare wall. The later part is placed only by images from elsewhere, which may just look the same; it can still be right. Look at it in a viewer. If it is wrong, film that spot again more slowly, or split the video there into two sections. |
| `COLMAP could not build a model` (register) / `result: FAILED at register (<section>); log: …` / few images registered | Look at `logs/<section>_register.log` and `report.html`. Photos taken in no particular order: set `register: {matcher: exhaustive}` and `floorsplat run <folder> --rerun register`. Too little overlap between neighbouring photos (≥ 60% shared view) or bare white walls: re-shoot with more overlap or add textured objects. |
| Photo folder: some photos not used | Only `.jpg/.jpeg/.png` directly in the folder are read (no sub-folders, no HEIC: convert to JPG). Photos of a different size than the majority are left out (one camera per section), and so are photos from a second camera or lens (EXIF model / focal length; `extract.mixed_cameras: all` keeps them, each with its own COLMAP camera). `extract.max_photos` (default 0 = all) limits the count. |
| Many frames dropped in `report.html` | Usually blur or fast turns. The report lists which frames and why. |
| `walls is out of date: rerun walls (walls/planes.json is from another model than the current data_clean)` (snap, repair or cleanup) | Registration or diagnose changed after walls ran. `floorsplat run <folder> --rerun walls`. |
| cleanup log: `warning: floaters: rule '<name>' would remove … splats (…% > 20%); not applied (wrong unit or settings?)` | A safety cap: one floaters rule may remove at most 20% of the splats. Usually the section's size is off (no floor found, or a wrong `scale.known_length`) or a `cleanup` setting is too strict. The other rules still ran; `clean.json` lists it under `skipped_rules`. |
| `clean.json` `huge.growth_capped: true` | `huge` splitting was limited (at most 64 pieces per splat, at most +50% splats) so the count does not explode. Nothing to fix; a few very large splats stay coarser. |

## LingBot (fast registration, `register.mode: external`)

Log: `logs/<section>_poses_lingbot.log`. Install steps: USAGE_EN.md, "Installing LingBot".

| Symptom | Fix |
|---|---|
| `LingBot unavailable: python not found / infer.py not found / weights model_weights.pt not found` | `tools.lingbot_python`, `lingbot_repo` (the clone with `infer.py`) or `lingbot_checkpoint` (folder with `model_weights.pt` + `config.json`) is wrong. Relative paths are read from the project folder; full paths are safer. `floorsplat init <folder>` fills them from one install it finds; `floorsplat check <project>` lists what is missing. To use poses you made yourself instead, set `register.external_poses`. |
| `LingBot unavailable: … demo_render/batch_demo.py not found` / `weights lingbot-map.pt or lingbot-map-long.pt not found` (1.0) | `tools.lingbot1_python`, `lingbot1_repo` (the `lingbot-map` clone) or `lingbot1_checkpoint` is wrong; `lingbot-map-stage1.pt` is refused (it is not the streaming model). `tools.lingbot_version` decides which version is used: `auto` takes 2.0 when its files are there, else 1.0. See [LINGBOT_V1.md](LINGBOT_V1.md). |
| `… LingBot-Map 1.0 is installed too but was not tried after this 2.0 failure` | 2.0 started and failed; FloorSplat does not swap versions after a failed run. Fix the 2.0 problem, or set `tools.lingbot_version: 1` and `--rerun poses`. |
| `cannot read LingBot-Map 1.0 output: no LingBot-Map 1.0 predictions …` / `… N predictions for M images` | `batch_demo.py` saved nothing ("No scenes to process", a crash: see the log) or skipped images (`--image_stride`, `--first_k` in `register.lingbot_args`). Remove those options and `--rerun poses`. `viser missing` in `floorsplat check`: `pip install -e ".[vis]"` in the 1.0 venv. |
| `LingBot failed (killed by the system, exit code -9: most likely out of memory …)` | The system (usually the out-of-memory killer) stopped LingBot, not FloorSplat. Use fewer images per section (`extract.max_frames`, or split the section), close other GPU programs (training, viewers), turn off `register.lingbot_depth`. `register.lingbot_low_memory` (on by default below 15 GB) uses less GPU memory and more RAM: 1,100 images ran on an 8 GB card. |
| `LingBot failed (timeout after register.lingbot_timeout_min …)` | FloorSplat stopped it after the time limit. Raise `register.lingbot_timeout_min` (default 180) or split the section. |
| `LingBot failed (exit code 1): … CUDA out of memory` | Same fixes as "killed" above. |
| `LingBot input order differs from image name order` / `… images missing from LingBot input` | LingBot must see the frames in name (time) order. Leave only the extracted `f_*.jpg` files in `frames/` (remove copies or other images), then `floorsplat run <folder> --rerun poses`. |
| `note: LingBot saw 56% of the image height (square input …)` | Portrait video: LingBot got a square input (`register.lingbot_portrait_wh`), which is better than its usual 512×288 but less sure than landscape. For more than 320 images try `register.lingbot_chunk: [150, 30]`. If registration looks wrong, use `register.mode: two_pass` or `self` for that section. |
| `warning: LingBot saw only 32% of the image height …` | Portrait (or very wide) video cropped to 512×288: the poses rest on a narrow band of each frame. They were made by an older version, or `register.lingbot_portrait_wh` is `[]` or `lingbot_args` sets a size. Set `lingbot_portrait_wh: [384, 384]` and `--rerun poses`, or use `register.mode: two_pass` or `self` for that section. |
| `… no poses_c2w … This is not LingBot-Map 2.0 infer.py output` / `intrinsics has N entries but poses_c2w has M` | Wrong LingBot version or an edited output folder. Update the `lingbot-map-v2` clone (LingBot-Map 2.0 `infer.py`) and run `--rerun poses`. |
| `every LingBot pose was invalid (… nan/inf, … not a rotation): the run diverged` | LingBot lost track on every frame (very dark, blurred or one plain wall). Run again, or use `register.mode: two_pass` / `self`. A few dropped poses only give a warning; `report.html` shows how many. |
| `warning: LingBot depth digest failed (…); poses kept` | A depth file is damaged or missing; registration still uses the poses, only `depth_planes` / `walls.depth_seed` are skipped. `--rerun poses` makes new output. |
| `note: external poses changed since register ran -> register runs again` | LingBot output (or the `register.external_poses` folder) changed after registration, so registration is redone on the new poses. The old result is moved aside (`*_prev_*` / unfinished folders), not deleted. |

## Building assembly (merge, link)

| Symptom | Fix |
|---|---|
| `matches_importer failed (stopped: no output for 60 min …)` while sections are placed | COLMAP printed nothing for an hour, so FloorSplat stopped it. Look at the end of the COLMAP log it names. If it really was that slow (learned features in `merge.seam_match_args` without a GPU), remove those options or lower `merge.auto_place_images`. |
| A room is placed wrong after merge, or `<section>: only put beside the others (no overlapping images)` | link usually fixes a small error. With a floor plan: **Adjust position in the building** in the web UI (drag / rotate the section on the plan); merge reruns by itself on the next run. Without a floor plan this button is not shown: open `merged/layout.json`, change that section's `matrix_4x4` (section → building; the last column is the x, y, z shift in metres) and set its `"source"` to `"manual"`, then `floorsplat run <folder>` (merge notices the edit; link and the later stages rerun after it). It is kept exactly where you put it; add `"pin": false` to the entry if the placement is rough and seam image alignment should refine it. If the message says that sections are joined to each other, move only the one it names; the rest follows. Filming an overlap between the two captures fixes it for good. |
| `link: <section>: no contact with >= 50 shared 3D points (weak tie to the building)` | The sections barely overlap. Film through the connecting doorway from both sides and add those frames, or accept the merge placement for that section. (A section with no contact at all, e.g. placed apart or by hand, is only a note.) |
| `merge: <section>: placed by hand ("source": "manual"), but its registration model changed since …` | That section was registered again, so its hand-made `matrix_4x4` was for the old model. Check it in the viewer: fix `matrix_4x4` if needed and set `"source"` back to `"manual"` (any edit of the entry, or deleting its `"model_identity"`, confirms it), or delete the entry to place it automatically; then run again. |
| `<section>: position in … not certain` | Placed by captured room only, and the plan fits nearly as well another way (named in the message) or badly. Check it with **Adjust position in the building** (**Place 1**, **Place 2** ... are the places that fit), or draw the section's route, start first, and run again. A plan with the real openings and recesses helps; plain boxes do not |
| `merge: sections without placement […]: …` | The message names the cause (no plan registration / captured room, `merge.auto_place` off, no registration model) and the fix. A hand-placed entry `{"matrix_4x4": …, "source": "manual"}` in `merged/layout.json` always works. The previous `building.ply` is kept. |
| `link: <section>: link moved it 1.20 m, yaw +4.0 deg, scale x1.010 from the start placement (…)` / `<section>: link could not attach it (kept the start placement, check it)` / report note `<a>-<b> at …: only 12 shared 3D points (weak contact)` | Check `link/link.json` and the top view in `report.html`. A wrong match between look-alike doors is possible; `link: {plan_doors: false}` uses camera contacts only. |
| link uses all disk space | Keep `link: {keep_work: false}` (default). Intermediate models are deleted as it goes. |
| link is very slow (~8 h for 7,200 images) | COLMAP's bundle adjustment runs on the CPU in the 4.2.1 Windows build. Known limit. |

## Final training (joint) and quality

| Symptom | Fix |
|---|---|
| Brush crashes at the start of joint (`dispatch group size ... 65535`) | The initial splat count exceeded what Brush can handle, or `--max-splats` was below it. FloorSplat caps both; if you set `joint.max_splats` by hand, keep it ≥ the init count and ≤ 16,000,000. |
| Out of GPU memory in joint | Lower `joint.max_splats` (e.g. 3,000,000 for 8 GB, 5,000,000 for 12 GB) or set `gpu_profile` to your GPU size. Budgets below 32 GB are estimates; please report what works. To try a smaller GPU's budget on a big card, set `FLOORSPLAT_VRAM_GB=8` (or 12, 16, 24) before `floorsplat run`. |
| `qa.json` `ok: false` | See `gates` and `warnings`. `budget`: too many splats for VR; lower `joint.max_splats`. `translucent`: expected to be high with Brush (~85%); the gate warns above 92%. `health`: NaN rows; rerun joint. `registration`: a section is only partly registered (`register: {matcher: exhaustive}`, more overlap, `--rerun register`). `placement`: a section was only put beside the others (see "A room is placed wrong" above). `holdout`: held-out PSNR below `qa.min_holdout_psnr`. `link`: link left warnings (see the link rows above). qa reruns by itself when its settings, the final PLY, `link.json`, `layout.json`, `holdout.json` or `plan.json` change. |
| Fog / curtains in doorways | Known limit (there is no setting for it yet). Keep `link` and `joint` on: training the whole building at once removes most of the door curtains that merging separately trained sections leaves. |
| Want a quality number | `joint: {holdout_frac: 0.1}` trains once more without 10% of the frames and scores them (`joint/holdout.json`). |

## Optional tools

- **LichtFeld Studio** (`train: {trainer: lichtfeld}`): GPL, built separately. Higher per-section quality; not used
  by joint.
- **LingBot-Map** (`register: {mode: external}`): CC BY-NC, **non-commercial use only**. 3.5–4.7× faster
  registration on two corridor sections. `floorsplat check` shows whether it is usable.
