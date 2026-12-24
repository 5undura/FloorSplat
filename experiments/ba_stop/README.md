# When bundle adjustment may stop (2026-12-24, CPU only)

**Result: same camera poses in 103 s instead of 235 s from a good start, and in 176 s instead of 967 s from a bad one.**
link, the seam repair and the loop repair now pass `--BundleAdjustmentCeres.function_tolerance 1e-6` (`colmap/runner.py`, `BA_STOP`).

## Why
COLMAP's `bundle_adjuster` sets this limit to 0, so "nothing improves any more" never ends a run. In the log of the first run below the
cost was final to 4 digits after 6 of 82 iterations, and most of the rest were rejected steps. 1e-6 is the default of Ceres itself.

## Test
BundleFusion `apt0` (data, registration and licence: `../rigid_align`), 2,140 images, COLMAP 4.2.1 on 4 CPU cores. The registered flat was cut
into 5 pieces and each piece moved, like sections before link's joint adjustment, then triangulated again. Intrinsics fixed, as in link.
Error = camera position against the sensor after the best similarity. "Moved" = largest difference to the camera positions of limit 0.

| Start (standard deviation per piece) | Step | Limit | Iterations | Time | Median error | Moved |
|---|---|---|---|---|---|---|
| 1.5 cm, 0.2 deg, 0.4% size | 1st | 0 | 82 | 235 s | 3.98 cm | |
| | | 1e-6 | 14 | 103 s | 3.98 cm | 0.03 cm |
| | | 1e-5 | 8 | 59 s | 3.98 cm | 0.11 cm |
| | | 1e-4 | 5 | 33 s | 3.99 cm | 0.36 cm |
| 7.5 cm, 1 deg, 2% size | 1st | 0 | 101 (cut off) | 967 s | 4.85 cm | |
| | | 1e-6 | 12 | 176 s | 4.85 cm | 0.84 cm |
| | | 1e-5 | 10 | 84 s | 4.85 cm | 0.84 cm |
| | 2nd | 0 | 101 (cut off) | 1012 s* | 4.24 cm | |
| | | 1e-6 | 9 | 51 s | 4.24 cm | 0.28 cm |
| | | 1e-5 | 5 | 40 s | 4.27 cm | 1.00 cm |

\* The test suite ran on the same cores for about 4 minutes of this one; compare the iterations.

1e-6 was chosen over the faster 1e-5 because the latter lost a little in the 2nd step.

## Limits
One flat, one computer. The saving on a building (bundle adjustment of 7,200 images took about 2.5 h on the PC) is not measured. The mapper got its own limit later (`../mapper_speed`); the
anchored registration (`finish: ba` / `windowed`, which also refines the lens) keeps its settings.

`prepare.py` makes the moved start (args: metres, degrees, size share, seed: `0.015 0.2 0.004 0` and `0.075 1.0 0.02 1`), then COLMAP's `point_triangulator`
and `bundle_adjuster` run as in `colmap/sfm_link.py` step 5, and `compare.py` prints the errors.
