# A faster incremental mapper (2026-12-24, CPU only)

**Result: a section of 1,100 images registers in 16 min instead of 45 min on one CPU core, with the same images and camera error.**
register now passes `--Mapper.ba_global_function_tolerance 1e-7 --Mapper.ba_local_function_tolerance 1e-7` to `mapper` and
`pose_prior_mapper` (`stages/register.py`, `MAPPER_STOP`). An option given in `register.mapper_args` replaces it.

## Why
On the lab PC register took 20.5 of the 25 hours of section stages (`../results/2026-12_paper.md`). COLMAP sets both limits to 0, so every bundle
adjustment inside the mapper goes on after nothing improves, as in `../ba_stop`.

## Test
BundleFusion `apt0` (data and licence: `../rigid_align`), every 4th frame, COLMAP 4.2.1, the same features and matches for every run. One section at
a time, one thread on one core, nothing else running; CPU time of the whole command. Error = camera position against the sensor after the
best similarity. "Quarter size" = size of each quarter of the section over the whole: far from 1 means it bends. All images were registered in
every run.

| Frames (images) | Seed | Time: default | 1e-7 | Median / p95 error: default | 1e-7 | Quarter size: default | 1e-7 |
|---|---|---|---|---|---|---|---|
| 5000-6120 (280) | 0 | 123 s | 51 s | 3.36 / 5.71 cm | 3.39 / 5.65 cm | 0.973-1.018 | 0.975-1.018 |
| | 1 | 152 s | 57 s | 3.17 / 5.65 cm | 3.35 / 5.79 cm | 0.975-1.014 | 0.975-1.017 |
| | 2 | 136 s | 56 s | 3.21 / 5.56 cm | 3.07 / 5.53 cm | 0.978-1.017 | 0.967-1.014 |
| 6800-7920 (280, one full turn) | 0 | 131 s | 53 s | 3.41 / 10.29 cm | 3.41 / 10.31 cm | 0.996-1.058 | 0.996-1.058 |
| | 1 | 94 s | 63 s | 3.67 / 9.94 cm | 3.66 / 9.97 cm | 0.977-1.051 | 0.977-1.052 |
| | 2 | 204 s | 75 s | 3.38 / 10.32 cm | 3.38 / 10.32 cm | 0.993-1.054 | 0.993-1.054 |
| 2600-5000 (600) | 0 | 418 s | 248 s | 3.77 / 8.90 cm | 3.77 / 8.91 cm | 0.960-1.024 | 0.960-1.024 |
| 0-4400 (1,100) | 0 | 2696 s | 965 s | 3.29 / 6.36 cm | 3.27 / 6.37 cm | 0.993-1.017 | 0.993-1.016 |

`pose_prior_mapper` (the default with a floor plan), seed 0, positions 0.4 m off (standard deviation, changing slowly along the walk), sigma 0.5 m:
3.34 / 5.71 cm before and after on 5000-6120, 3.57 / 10.31 cm before and 3.55 / 10.40 cm after on 6800-7920. It was faster too (156 to 56 s, 217 to 57 s),
but other programs ran on the computer during the slow ones.

## Not taken
On the two 280-image sections, seeds 0 to 2 (default: median 3.17-3.67 cm):
- **Limit 1e-6**: about as fast as 1e-7. One result was worse than any default one (6800-7920 seed 2: p95 11.06 cm, largest quarter size 1.076).
- **1e-6 and global adjustment every 30% of growth instead of 10%** (`ba_global_frames_ratio`, `ba_global_points_ratio` 1.3): the fastest (41 to 56 s,
  with other programs running), but two of six had a worse median than any default one: 3.87 cm on 5000-6120 and 4.16 cm on 6800-7920. A bundle adjustment
  afterwards did not repair the first.
- **1.3 alone**: no loss in 5 runs, but a smaller saving (77 to 160 s, with other programs running). Not tried together with 1e-7.
- `ba_global_ignore_redundant_points3D` on top of 1e-6 and 1.3: little more (43 instead of 45 s, 36 instead of 41 s).

## Limits
One flat, one computer, one core. **Not measured on the PC or on a building**: how much of the 1.4 to 5.1 hours per section it saves is unknown, because
register also runs matching, pair verification and the loop repair (which got its own limit in `../ba_stop`).

`run.py` registers one section, `score.py` prints the errors.
Sources: [COLMAP FAQ, speeding up bundle adjustment](https://colmap.github.io/faq.html), [COLMAP issue 116](https://github.com/colmap/colmap/issues/116),
[growth ratio 1.3 measured by ooosplat](https://github.com/ooolabdev/ooosplat/blob/main/tests/sfm-speed/RESULTS.md).
