# Learned features for placing sections (2026-12-25, CPU only)

**Result: not built in. ALIKED + LightGlue placed no corridor pair that SIFT had refused, put more matches on look-alike places, and took
6 to 8 times as long on these pairs. In a furnished flat it placed one section that SIFT's first search misses, but the second search finds
that one anyway.** No wrong placement in either.

## Test
Only the placement (`auto_place`, first search, 60 images per section) changes; the sections stay registered with SIFT. ALIKED N16ROT and
LightGlue as in COLMAP 4.2.1. Limits for accepting a position unchanged.

- **Corridors**: ADVIO, sections registered again as in `../corridor` (data and licence there), only pairs that SIFT refused.
- **Flat**: BundleFusion `apt0`, pairs of `../first_search`.

## Settings, tried on the flat
| Matching | 3800/2600 | 3800/1000 |
|---|---|---|
| LightGlue, lowest score 0.1 (COLMAP's default) | refused, 18% agree | refused, 14% agree |
| LightGlue, lowest score 0.5 | placed, 0.6 cm | placed, 1.2 cm |
| Brute force | refused, 47 points | refused, 47 points |
| SIFT (`../first_search`) | placed | placed |

With the default score most matches are wrong ones and right positions are refused. At 0.1 a third pair (0-2120/5680-6120) was placed 9.6 cm
off by the older method that steps in when the votes disagree. **Everything below uses 0.5, which was chosen after seeing these three pairs at 0.1.**

## Corridors
| Pair | SIFT | ALIKED + LightGlue 0.5 | Its best position |
|---|---|---|---|
| 13a, 13f: overlap | refused, another place has 268 of 485 points | refused, 569 of 580 | 12.5 m off |
| 17b, 17c: next to each other, same doors | refused, 35% agree, 116 of 152 | refused, 32%, 148 of 229 | 10.3 m off |
| 17a, 17b: 2.8 m apart | refused, no image attached | refused, 27%, 27 of 31 | 18.4 m off |
| 13d, 17c: different corridors | refused, 26%, 48 of 62 | refused, 27%, 203 of 334 | |

- Best position = the one with the most votes, before the limits refuse it; median camera distance to the reference (good to 0.2 to 0.9 m).
  13f came out bent in `../corridor`, so part of its 12.5 m may be the section itself.
- More matches did not help: between two different corridors they rose from 62 to 334 points. The limit of 30 points means nothing there; only
  the share that agrees and the test for a second place held.
- Not finished: 19c/19d and 13c/13d hit FloorSplat's limit of one hour per COLMAP command.

## Flat
| | SIFT | ALIKED + LightGlue 0.5 |
|---|---|---|
| 3800/2600, 3800/1000 | placed | placed, 0.6 and 1.2 cm |
| 0-2120/5680-6120 (overlap in few frames) | refused; second search 1.6 cm | placed, 1.3 cm |
| No right place: 3 mirrored, 1 unrelated | 0 placed | 0 placed |

One mirrored pair came close: 29 points of the 30 needed, 48% agreed. The other pairs of `../first_search` were not run with 0.5.

## Time per pair
Other jobs ran on the same 4 cores, so only the order of size counts.

| | SIFT | ALIKED + LightGlue |
|---|---|---|
| Corridors | 239 to 505 s | 1,805 to 2,025 s (3 pairs); 13a/13f over an hour of matching |
| Flat | 89 s (`../first_search`, less busy) | 1,609 to 3,097 s |

On a GPU matching would be much shorter; not measured.

## Limits
Four corridor pairs, only one of which clearly overlaps: enough to say that it brings no gain here and nearly fooled the point limit, not enough
for a rate. One set of weights, one score.

To try it on own data: `merge.seam_extract_args` and `merge.seam_match_args` take the options in `flat.py`. COLMAP downloads the weights:
[ALIKED](https://github.com/Shiaoming/ALIKED) BSD-3-Clause, [LightGlue](https://github.com/cvg/LightGlue) Apache-2.0.

## Repeat
```
FLAT_WORK=<as in ../rigid_align> COLMAP=<colmap> python flat.py n16-lg0.5 3,6,11,12,13,14,16
COLMAP=<colmap> python <here>/corridor.py n16-lg0.5 13d:17c,17b:17c,17a:17b,13a:13f      # in the folder of ../corridor
python <here>/refused.py <repository>
```
