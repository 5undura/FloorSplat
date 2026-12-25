# Less disk (2026-12-25, CPU only)

**Result: the training images take less than half the space at JPEG quality 95 (now the default), and `floorsplat clean`
removes what no later stage reads. Smaller stored frames register as well, but stay off until trained on a GPU.**

## Data
- `room` of Mip-NeRF 360 (https://jonbarron.info/mipnerf360/): camera photos of 3114x2075 with a COLMAP reference. Not part of this repository.
- Two sections of a public indoor phone video (640x480, 309 and 308 frames), for whole FloorSplat runs.
- **No 4K phone video**: none with a usable licence could be downloaded. Frame size was tested by shrinking `room`, so it says how
  much a smaller size loses, not how large 4K iPhone frames are.

COLMAP 4.2.1, CPU build.

## 1. What takes the space
Phone project (617 frames at 640x480, up to merge, stub trainer), 1.31 GB in all:

| What | MB | Read again by |
|---|---|---|
| `merged/auto_place` (databases, models) | 519 | nothing: `result.json` is the cache |
| `colmap/db.db`, 2 sections | 231 | `--rerun register` and later repairs only |
| `data/images`, 2 sections | 96 | training, link, joint |
| `frames/`, 2 sections | 48 | `--rerun` of prior, poses, register only |

- `data/images` was twice as large as the frames it is made from (COLMAP's default quality).
- A finished link keeps its database (214 MB here) and a second model (32 MB); nothing reads them.
- With a floor plan, register copies the database several times; about 70% of each copy is descriptors, which the mapper does not read.

## 2. Quality of the undistorted images
20 `room` photos (made slightly distorted in the camera model), saved as frames at quality 95, undistorted by COLMAP. PSNR
at 1920 px wide against undistorting a lossless copy.

| Setting | MB per image | PSNR (worst image) |
|---|---|---|
| COLMAP's default | 2.63 | 49.3 (48.6) |
| 98 | 1.70 | 49.1 (48.4) |
| **95** | **1.20** | **48.5 (47.7)** |
| 90 | 0.79 | 47.5 (46.5) |
| 85 | 0.60 | 46.6 (45.5) |
| 95, at most 2560 px | 0.90 | 46.5 (44.3) |
| 95, at most 1920 px | 0.57 | 44.6 (41.5) |

PNG would be 7.3 MB per image instead of 1.38 (JPEG 95, frames of 3114 px).

**Link**, 78 `room` images at 2048 px split into two sections, the second moved by 18 cm and 3 degrees (camera path scaled to 6 m).
Error of the second section against the reference: 1.4 and 1.6 cm with the files as they were (two runs), 0.25 cm saved
again at 98, 0.30 cm at 95, 0.27 cm at 90. So 95 is not worse; the differences are not a ranking of the qualities.

On the phone sections (weak link, no reference) the second section moved by 0.7 to 3.0 cm between runs at COLMAP's default quality
and by 2.3 to 6.3 cm between default and 95, but two runs at 95 from different start placements were also 7.4 cm apart. This
link is too loose to tell the qualities apart.

## 3. Size of the stored frames
The first 60 `room` photos, `floorsplat run --until register`, one run each. All three keep the same 40 images (the rest is a second piece).

| Width | MB per frame at quality 95 | Points | Error, median (max), % of the path's extent | Database |
|---|---|---|---|---|
| 3114 | 1.38 | 23,649 | 0.038 (0.128) | 119 MB |
| 2048 | 0.65 | 25,235 | 0.041 (0.092) | 117 MB |
| 1557 | 0.42 | 17,034 | 0.054 (0.124) | 79 MB |

The database hardly shrinks: features per image are capped. It is 2.0 MB per image here; with images as large as the
frames and the models, register needs about 5.5 GB per 1,000 4K images. The estimate said 2.0 and is corrected.

## 4. Database copies without descriptors
A public flat of 2,140 images: 656 -> 192 MB. `room` (60 images): 124 -> 33 MB; mapper (one thread, same seed), point_triangulator
and image_registrator gave byte-identical models from both.

## 5. `floorsplat clean` on the phone project
- `--remove work old inputs`: 1,313 -> 509 MB, every stage still counted as done.
- After `work`, `--rerun merge` reused all four stored alignments.
- After `inputs`, `--rerun extract` wrote the same 617 frames byte for byte.

## Not measured
Training. On the PC: one section with `register.image_quality` -1 and 95, then with `extract.max_size: 2560`, and compare
`train.eval_list` PSNR. Real sizes of 4K iPhone frames, and `clean` on Windows.
