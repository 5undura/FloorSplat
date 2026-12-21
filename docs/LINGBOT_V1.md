# LingBot-Map 1.0 as a fallback pose backend

FloorSplat's fast registration (`register.mode: external`) gets its first camera poses from a learned model.
It uses LingBot-Map 2.0 when that is installed, otherwise LingBot-Map 1.0, and otherwise nothing: the poses stage
then fails with "LingBot unavailable", and `register.mode: two_pass` registers with COLMAP alone.
`tools.lingbot_version` (`auto` | `2` | `1`, default `auto`) picks the version; `floorsplat check` prints which one
will be used and its licence.

Research done 2026-12-20 by reading the upstream repositories and model cards. A real run on one section passed on
2026-12-21 on an RTX 5090 (32 GB) under Windows 11: see "Measured on a GPU PC". The automated tests still use a fake
`batch_demo.py` that writes the same files. Smaller GPUs have not been tried, only a memory cap on the 5090.

## Licence (code and weights checked separately)

| | Code | Weights |
|---|---|---|
| LingBot-Map 2.0 | CC BY-NC 4.0 ([README, License](https://github.com/Robbyant/lingbot-map-v2#license)) | CC BY-NC 4.0 ([HF `robbyant/lingbot-map-v2-base-streaming`](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming), licence tag `cc-by-nc-4.0`) |
| LingBot-Map 1.0 | Apache-2.0 ([LICENSE.txt](https://github.com/Robbyant/lingbot-map/blob/main/LICENSE.txt), README "License") | Apache-2.0 ([HF `robbyant/lingbot-map`](https://huggingface.co/robbyant/lingbot-map): licence tag `apache-2.0`, model card "released under the Apache License 2.0") |

- The 1.0 model card says nothing about commercial use. Apache-2.0 allows it, provided you keep the licence and
  NOTICE terms.
- Per the paper (`lingbot-map_paper.pdf` in the repo, section 4.1), the 1.0 backbone is initialised from
  DINOv2-Large, which is Apache-2.0. The architecture follows VGGT, but the paper does not say VGGT weights were
  used. The `lingbot-map-stage1.pt` checkpoint "can be loaded into the VGGT model", but FloorSplat refuses to use it.
- The training data licences are not covered here. This is not legal advice: a commercial user should check the
  licences themselves.

## How FloorSplat runs 1.0

Read from [`demo_render/batch_demo.py`](https://github.com/Robbyant/lingbot-map/blob/main/demo_render/batch_demo.py)
and [`demo_render/demo.py`](https://github.com/Robbyant/lingbot-map/blob/main/demo_render/demo.py) at commit
`238d9d7` (2026-12-10). The root `demo.py` only opens an interactive viser viewer and saves nothing.

```
<venv python> <clone>/demo_render/batch_demo.py --input_folder <section>/frames
    --output_folder <section>/external/lingbot/raw --model_path <lingbot-map.pt>
    --image_extension .jpg --mode streaming --keyframe_interval <k> --no_render --save_predictions
    [--use_sdpa] [--compile]  + register.lingbot_args
```

- When `--input_folder` holds the images directly, it is one scene named after the folder. Predictions go to
  `raw/frames/frame_%06d.npz`, one file per image, in sorted path order (`*.jpg` and `*.JPG`).
- Each frame's npz holds `extrinsic` [3,4] (world-to-camera, OpenCV axes; `postprocess` inverts the camera head's
  c2w), `intrinsic` [3,3] (processing size, principal point at the centre), `depth` [h,w,1], `depth_conf`, and also
  `pose_enc` and `images`; a `meta.npz` sits next to them. That is 3.05 MB per frame at 518×294 (measured), so about
  3.4 GB for 1,100 frames. FloorSplat keeps this raw output.
- Processing size: the width becomes 518, the height becomes round(H·518/W/14)·14, and a taller image is
  centre-cropped to 518 rows (`lingbot_map/utils/load_fn.py`, crop mode). A 4K 16:9 frame becomes 518×294 with no
  crop. This is not 2.0's cover resize. The converted manifest records `"resize": "width_crop14"`, and the K and depth
  pixel mapping use that rule.
- `--keyframe_interval`: batch_demo defaults to 1. `demo.py` uses ceil(n/320) above 320 frames, because the model
  was trained on 320 views. FloorSplat passes that rule.
- `--use_sdpa` is passed when flashinfer is missing (always on Windows). 1.0 has its own SDPA path, so no shim is
  needed. `--compile` is opt-in upstream and is passed only when `register.lingbot_compile: true`.
- Requirements: torch **and torchvision** first (2.8.0 and 0.23.0, cu128), then `pip install -e .` **and**
  `pip install -e ".[vis]"`, because batch_demo imports `lingbot_map.vis` → viser. The clone's `pyproject.toml` does
  not list torchvision, and without it batch_demo.py stops on import; `floorsplat check` reports that. With `--no_render`, open3d, Kaolin and the CUDA extensions are not needed. The README recommends
  torch 2.8.0 cu128 and FlashInfer.
- Exit code = number of failed scenes. If nothing is found, it prints "No scenes to process." and exits with 0.
  FloorSplat treats that case as a failure, because no predictions were saved.
- GPU memory: the README's "Running on Limited GPU Memory" offers `--num_scale_frames 2`. That was not enough under a
  12 GiB cap; add `--kv_cache_sliding_window 16` (numbers below). Predictions are offloaded to the CPU in batch_demo.
  A community 8 GB fork is linked from the README but was not reviewed.
- On Windows FloorSplat sets `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` for the run, unless you set an
  allocator yourself. With PyTorch's default allocator the growing KV cache left 75 GiB reserved for 14.6 GiB in use,
  and Windows moved the excess to system RAM.
- Weights: download `lingbot-map.pt` (balanced, about 4.6 GB) from [robbyant/lingbot-map](https://huggingface.co/robbyant/lingbot-map),
  or `lingbot-map-long.pt` ("better suited for long sequences"). There is no download script in the repo; use
  `hf download robbyant/lingbot-map lingbot-map.pt --local-dir <clone>/checkpoints` (older huggingface_hub versions
  name the command `huggingface-cli download`). `floorsplat init`
  finds the clone (it contains `demo_render/batch_demo.py` and `lingbot_map/`), its venv and the weights.

After the run, `lingbot_v1.convert` writes `manifest.json` and `000000_<n>.npz` (`poses_c2w`, `intrinsics`,
`raw_indices`, plus `depth`/`depth_conf` with `register.lingbot_depth`) in the 2.0 layout, so register, depth cues
and the staleness checks read both versions the same way. The pose fingerprint includes the version: switching
between 1.0 and 2.0 counts as a pose change.

## What 1.0 lacks compared with 2.0

- 1.0 has no manifest, status or input order of its own. FloorSplat rebuilds them from batch_demo's image listing,
  and the run fails if the number of predictions differs from the number of images (for example when
  `--image_stride` is used).
- 1.0 has no `persistent_raw_ids` or keyframe bookkeeping. Depth and intrinsics are available, as in 2.0.
- In auto mode, a 2.0 run that fails is not retried with 1.0. The error message says 1.0 is installed and that
  `tools.lingbot_version: 1` selects it.

## Measured on a GPU PC

2026-12-21, NVIDIA GeForce RTX 5090 (32 GB), driver 610.88, Windows 11, Python 3.12.10, torch 2.8.0+cu128, torchvision
0.23.0, viser 1.1.1, no flashinfer, COLMAP 4.2.1, clone at `238d9d7`, `lingbot-map.pt` (4.63 GB). Input: one corridor
sample, 1920×1080, 236 frames, processed at 518×294 with `--keyframe_interval 1`.

- **Arguments**: `batch_demo.py --help` lists every argument FloorSplat passes, plus `--num_scale_frames`.
- **Windows**: the SDPA path runs without flashinfer, and viser installs and imports.
- **Output**: `raw/frames/frame_000000.npz` to `frame_000235.npz` with the keys above; `manifest.json` and
  `000000_000236.npz` were written and read back. Raw output: 687 MB on disk (3.05 MB per frame).
- **Poses stage** (all 236 frames; GPU memory is the nvidia-smi peak of the whole card, desktop included):

  | Allocator | Time | Peak GPU memory |
  |---|---|---|
  | PyTorch default | 229.5 s | 32,144 MiB (card full) |
  | `cudaMallocAsync` (now set on Windows) | 46 s | 19,463 MiB |

  On the 59 frames compared, extrinsics and depth are bit-identical between the two.
- **Register**: passed in 8.0 min with 216 of 236 images. An earlier COLMAP-only registration of the same video placed
  214, so most of the missing images are hard for COLMAP too.
- **Agreement with COLMAP** (after a similarity fit; position error as a share of the bounding-box diagonal of the
  camera path):

  | Compared | Images | Rotation, median | Position, median |
  |---|---|---|---|
  | Raw 1.0 poses vs the COLMAP-only model | 214 | 3.43° | 2.59% |
  | Raw 1.0 poses with the low-memory arguments vs the COLMAP-only model | 214 | 6.53° | 4.57% |
  | Final registration from 1.0 poses vs the COLMAP-only model | 214 | 0.31° | 0.06% |
  | Final registration from low-memory 1.0 poses vs the COLMAP-only model | 213 | 0.19° | 0.07% |

- **Memory under a cap**: torch was limited on the 5090 with `set_per_process_memory_fraction`. This imitates a smaller
  card; it is not a run on one. "Reserved" is what torch holds, without the desktop.

  | Arguments | Cap | Frames | Result |
  |---|---|---|---|
  | defaults | none | 236 | 18.3 GiB reserved |
  | defaults | 12 GiB | 100 | out of memory |
  | `--num_scale_frames 2` | 12 GiB | 100 | out of memory |
  | `--num_scale_frames 2 --kv_cache_sliding_window 32` | 12 GiB | 100 | finished, 12.8 GiB reserved (over the cap) |
  | `--num_scale_frames 2 --kv_cache_sliding_window 16` | 12 GiB | 236 | finished, 10.7 GiB reserved |
  | `--num_scale_frames 2` | 8 GiB | 100 | out of memory while loading the weights |

  Loading needs 8.7 GiB, because batch_demo loads the checkpoint onto the GPU next to the model. No argument changes
  that, so 8 GB is probably too small. For 12 GB use
  `register.lingbot_args: [--num_scale_frames, 2, --kv_cache_sliding_window, 16]`. Without a cap the poses stage then took
  32 s and the whole card peaked at 11,883 MiB (383 MiB of it used before the run), which is tight on 12 GB. Its raw
  poses are less accurate, but registration still placed 214 of 236 images, as close to COLMAP as with the defaults.
- **Depth** (`register.lingbot_depth: true`): the poses stage took 47 s (peak 19,797 MiB) and kept 60 depth images
  (37 MB). Register then placed 217 of 236 images and turned 55 of those depth images into 245,481 points, with a floor
  and a ceiling plane found (per-frame scale spread 4.9%, depth/pose scale ratio 1.050, drift along the section 13.6%).
  Turning the option on after register has finished does not rerun register: use `--rerun register`.

- **Long 4K section** (2026-12-21, same PC; experiment 2 of
  [experiments/results/2026-12_paper.md](../experiments/results/2026-12_paper.md)): one room video, 28,840 frames at
  59.94 fps, 1,100 frames kept, default `register.lingbot_args`. batch_demo ran with `--keyframe_interval 4`.

  | Frames | Poses stage | Peak GPU memory (whole card) | Before the stage | Raw output | Registered |
  |---|---|---|---|---|---|
  | 1,100 | 3.5 min | 20,600 MiB | 1,430 MiB | 3.2 GB | 989 / 1,100 (register 44 min) |

  Memory reached 20.5 GB within 50 s and stayed flat to the last frame, so on this card the cost does not grow with
  section length past that point. Other runs were using the CPU at the same time; the GPU was idle before the stage.

## Still to verify on a GPU PC

1. Time and memory on a real 3060 Ti 8 GB and 5070 12 GB (the PC above has neither).
2. A long section with the low-memory arguments (the 1,100-frame 4K run above used the defaults).
3. `auto` choosing 2.0 when both versions are installed. On the PC above the 2.0 clone and venv exist but its weights do
   not, and `floorsplat check` chose 1.0 and said why; the case with both is covered by the automated tests only.
4. Linux, with and without flashinfer.

Sources: <https://github.com/Robbyant/lingbot-map>, <https://huggingface.co/robbyant/lingbot-map>,
<https://huggingface.co/api/models/robbyant/lingbot-map> (licence tag, file list), <https://github.com/Robbyant/lingbot-map-v2>,
<https://huggingface.co/api/models/robbyant/lingbot-map-v2-base-streaming>.
