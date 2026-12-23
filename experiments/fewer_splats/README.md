# Fewer splats after training (2026-12-24, one CPU core)

**Result: merging splats down to half cost 0.28 dB against real photos and halved the SPZ.** `floorsplat export-spz <project> --keep 50`.
Off by default; needs PlayCanvas SplatTransform (MIT, npm), which export-web already uses. Not yet run on one of our buildings.

## Test
Deep Blending `playroom`, the 3DGS model published by its authors (1,916,379 splats, SH degree 3, 475 MB, 86% below opacity 0.5), used only to
measure and not stored here. 28 of the 225 photos (every 8th, one could not be downloaded), at 640 x 421, drawn by a small CPU rasteriser with
opacity limited to 1, as ordinary viewers do. Whether the published model was trained without these 28 photos is not known, so compare the rows
and not the absolute numbers. "Contribution" = light a splat adds to the other 197 views.

| Splats kept | How | PSNR to photos | PSNR to the full model: mean / worst view |
|---|---|---|---|
| 100% | | 34.84 | |
| 75% | drop least opaque | 34.91 | 43.8 / 36.5 |
| | drop least contribution (max) | 35.03 | 51.3 / 44.2 |
| | SplatTransform `--decimate` | 34.52 | 46.3 / 40.0 |
| | SplatTransform `--decimate-adaptive` | 34.72 | 45.2 / 40.9 |
| 50% | drop least opaque | 33.03 | 34.9 / 30.4 |
| | drop least contribution (max) | 34.66 | 40.4 / 31.9 |
| | `--decimate` | 34.00 | 40.4 / 36.1 |
| | **`--decimate-adaptive`** | 34.56 | 41.0 / 36.3 |
| 25% | drop least opaque | 26.22 | 26.1 / 19.7 |
| | drop least contribution (max) | 30.39 | 31.0 / 22.0 |
| | `--decimate` | 32.79 | 36.3 / 32.1 |
| | **`--decimate-adaptive`** | 33.33 | 36.7 / 32.1 |

| `--decimate-adaptive` | PLY | SPZ | Time | Peak memory |
|---|---|---|---|---|
| all | 475 MB | 45.5 MB | | |
| 75% | 356 MB | 34.4 MB | 132 s | 1.6 GB |
| 50% | 238 MB | 22.6 MB | 168 s | 1.8 GB |
| 25% | 119 MB | 11.0 MB | 200 s | 2.1 GB |

## Reading it
- Dropping by contribution is as good down to half, but needs every camera drawn (291 s for 197 small views here), and views nobody filmed
  fall apart first (worst view). Merging needs no cameras.
- Merged splats can need more than full opacity. The PLY this is written through limits it to 1, because SPZ has no room for more.

## Limits
One room, 1.9 million splats. The rasteriser is a throwaway script and is not kept here. Time and memory for 15 million are not measured. See-through walls and door fog, the usual fault of our
buildings, were not looked at.
