# Time spent in FloorSplat's own code (2026-12-24, CPU only)

**Result: the wall see-through measurement took most of FloorSplat's own CPU time per section and now takes 17 s instead of 150 s, with the
same numbers. Revisit checks are 2.5x faster. The rest is either small or already in compiled code.**

## Test
BundleFusion `apt0` (data and licence: `../rigid_align`), 1,100 registered images, 64,461 points, 114,789 image pairs built from the shared points.
No GPU: Brush was replaced by a script that scatters 3 million splats (SH degree 2) round the points. A second section with 1.5 million
splats was used for merge. Numbers are CPU seconds of the Python process (COLMAP and ffmpeg not counted), one thread, on a 4-core machine
that other jobs shared, so expect 10-20% noise.

## Changes
| Code | Input | Before | After | Difference in results |
|---|---|---|---|---|
| See-through: `walls/repair.py`, `walls/vrview.py` | 3 M splats, 1 plane | 150 s, 2,479 MB | 17 s, 1,591 MB | rays: 1.7e-13; reported numbers: 0 |
| Whole train stage without Brush | same | 122 s, 2,482 MB | 24 s, 1,600 MB | |
| Revisit check: `colmap/revisit.py` `assess` | 103,872 pairs | 20.0 s | 8.1 s | 0 |
| same, poses and points disturbed | 103,872 pairs | 33.8 s | 13.7 s | 0 |

- See-through: a splat is only paired with a ray it can add opacity to. Before, each ray took every splat within 30 cm and all large splats.
- Revisit: rotations and the 3D point of each feature are looked up once per image, not once per pair.
- Two places only use more cores; CPU seconds stay the same. The pair check (`colmap/pair_verify.py`) computes relative poses on up to 8
  threads: on a seventh of the pairs (16,399) the kept and dropped pairs were identical in 3 modes, and 4 threads were ready to run on the 4
  cores. The nearest-neighbour searches in `seams.split_owner` and merge use all cores: the same owner for all 4.5 million splats.
  **The gain in waiting time was not measured**: all cores were busy with other jobs, and there it was none.

## Profile (3 M splats, 1,100 images; before the changes unless marked)
| Stage or code | CPU s | Peak MB |
|---|---|---|
| Pair check (`verify_pairs`), 114,789 pairs | 307 | 413 |
| train, without Brush | 122 | 2,482 |
| finetune, without Brush | 120 | 2,487 |
| merge, 2 sections, 4.5 M splats | 66 | 781 |
| Revisit check, 103,872 pairs | 48 (with profiler) | 413 |
| export-spz, 3.8 M splats | 24 | 1,162 |
| Frame selection, 360 frames of 4K | 24 | not measured |
| cleanup | 20 | 1,433 |
| diagnose | 16 | 223 |
| export-nav, 3.8 M splats | 11 | 271 |
| walls | 9 | 274 |
| joint, without Brush, 3.8 M splats | 8 | 1,243 |
| fill | 7 | 1,180 |
| register from an imported model, qa, report | 1 each | 735 or less |

A building of 15 million splats (the section five times, side by side):

| Code | CPU s | Peak MB |
|---|---|---|
| Joining the PLYs (`plyio.merge_files`) | 17 | 401 |
| export-spz | 90 | 1,623 |
| export-nav | 25 | 277 |

Extrapolated, not measured: 10 such sections would save 10 x 2 x 98 s = 33 minutes of CPU time in train and finetune.

## Looked at and left alone
- The angle test in `seams.split_owner`: a version without the 3D arrays gave the same owners but only 5% less time.
- Frame selection reads each video twice; one pass would save part of the decoding only (8 of 24 s in the test clip). Not tried.
- `see_through_votes` in cleanup (12 s per section), the line detector of the bend warning (14 s), SH rotation in merge (8 s).

## Limits
- One flat, and wall detection found only the floor in it. The see-through time grows with the number of planes.
- Splats are synthetic; trained ones have other sizes, so the factor will differ.
- Not profiled: link's Python code (feature extraction on the CPU took too long), masks, snap and repair (did not run on this section).

The equality checks on small inputs are in `tests/test_z_code_speed.py`.
