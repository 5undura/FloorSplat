# Where the time of register goes, besides the mapper (2026-12-24, CPU only)

**Result: 18% fewer image pairs to match on a section of 1,100 images and 2 instead of 5 refinement rounds where nothing is off, with
the same camera error.** register now also writes the seconds of every step, which no PC run so far has recorded.

## What is known from the PC
`../results/2026-12_paper.md` has only the total: 1.4 to 5.1 hours of register per section (20.5 h for six). `docs/TECH_REPORT.md` 4-4 gives 3 to 4 hours
with COLMAP and 40 to 67 min when LingBot gives the first poses. That way skips pass 1 and pass 2 but still matches and refines, so most of the time was the
two mapper passes (`../mapper_speed`). How the rest splits is not recorded: from now on `colmap/times.jsonl`, and `seconds` in `register.json`.

## Profile here
BundleFusion `apt0` (data and licence: `../rigid_align`), every 4th frame, 640x480, sensor positions with a smooth 0.4 m error as the route. Whole register stage, two CPU
cores, defaults with the faster mapper. **Matching runs on the graphics card on the PC**, so its share here says nothing about the PC. Another program ran beside the long one.

| Step | 280 images | 1,100 images |
|---|---|---|
| Features | 0.7 min | 3.2 min |
| Matching neighbours | 1.1 min | 7.2 min |
| Pass 1 | 0.2 min | 1.4 min |
| Matching candidates | 4.7 min (33,670 pairs) | 74.1 min (162,995 pairs) |
| Pass 2 | 1.1 min | 17.2 min |
| Revisit refinement, 5 rounds | 0.6 min | 7.7 min |
| Undistortion | 0.1 min | 0.2 min |
| FloorSplat itself (mostly the pair check) | 0.2 min | 1.9 min |

## Candidate pairs
Each image is matched with its 300 nearest. Most pairs share nothing: 7,793 of 39,060 (neighbours included) had 15 or more matches in the first section, 64,504 of 184,785 in the second.
Pairs that look more than 90 degrees apart in pass 1 are now left out (`_spatial`). The rest of the list is exactly the one `spatial_matcher` makes (checked on both sections).

| 1,100 images | Candidate pairs | Pairs with 15+ matches | Median / p95 / max error | Quarter size |
|---|---|---|---|---|
| All | 162,995 | 64,504 | 3.37 / 6.21 / 9.8 cm | 0.992-1.017 |
| Without those over 90 degrees | 129,740 | 64,373 | 3.38 / 6.23 / 9.8 cm | 0.992-1.017 |

Error = camera position against the sensor after the best similarity, after refinement. The second row was made by deleting the pairs from the finished database, then running
the pair check, pass 2 and the refinement again.

- 75 degrees would leave out 49,927 pairs, but 686 of them had matched. Not taken.
- **Short pieces of pass 1 are not trusted.** In the 280-image section pass 1 broke up, and pieces of 27 and 28 images were fitted to the route 68 and 47 degrees
  turned. With them 251 pairs that had matched would have been lost. Only pieces with at least 100 poses count (the ones here were up to 15 degrees off), so that section skips nothing.

## Refinement rounds
The rounds at 80, 40 and 20 px pull two visits of one place together. When no group of images is off and at most 1% of the same-place pairs are over 10 px, only 10 and 4 px run.

| | Rounds | Median / p95 / max error | Revisit pairs |
|---|---|---|---|
| 1,100 images | 5 | 3.38 / 6.23 / 9.8 cm | 0.29 px |
| | 2 | 3.34 / 6.23 / 9.8 cm | 0.29 px |
| 280 images | 5 | 3.50 / 6.73 / 8.8 cm | 0.34 px |
| | 2 | 3.40 / 5.74 / 8.3 cm | 0.34 px |

The two long corridors of the building had groups 25 to 400 px off, so they keep all rounds.

## Not taken
Bundle adjustment of `mode: external` and `anchored` (two rounds, lens free) from drifting poses, with a stop limit (`finish.py`, CPU time of both rounds):

| | COLMAP default | 1e-7 | 1e-6 |
|---|---|---|---|
| 280 images, seed 0 | 63 s, 3.35 / 5.58 cm | 27 s, 3.35 / 5.61 cm | 12 s, 2.98 / 6.01 cm |
| 280 images, seed 1 | 125 s, 4.29 / 7.29 cm | 31 s, 4.30 / 7.29 cm | 15 s, 5.69 / 9.14 cm |
| 1,100 images | 357 s, 9.88 / 19.05 cm | 291 s, 9.97 / 19.43 cm | not run |

At the usual section size 1e-7 saves a minute and ends slightly worse, because the 100 iterations are the limit there. 1e-6 is worse. Left as it was.

## Limits
One furnished flat, one computer, small images. **No time measured on the PC or on a building.** The refinement was only tried where nothing was off. A corridor walked both ways should skip more
pairs (the way back looks 180 degrees away), but that is not measured.

`prof.py` runs the stage on one section, `finish.py` the last table; `../mapper_speed/score.py` prints the errors (frame number = last part of the image name here).
