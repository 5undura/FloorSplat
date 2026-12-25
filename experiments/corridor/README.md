# Corridors with doors that look alike (2026-12-24, CPU only)

**Result: of 23 pairs of sections, the first search placed 4 right, refused 18 and placed 1 wrong: a corridor put onto another one
because both show the same exit sign. Matches that all sit on one small thing no longer count, and that pair is now refused.** Two
weak spots stay open: sections that are bent themselves, and the size guess where there is no plain floor.

## Data
[ADVIO](https://github.com/AaltoVision/ADVIO) videos 13 to 19 (iPhone 6s, 720x1280, two office buildings, licence CC BY-NC 4.0:
only measured with, nothing of it is in this repository). 19 sections of 12 to 28 s, 110 images each at most, registered separately with COLMAP.
Reference = ARKit poses moved onto ADVIO's positions, because ADVIO's own orientation is tilted by up to 10 degrees. It is good to
0.2 to 0.9 m and about 10% in size, so smaller errors than that mean nothing here. (More on how far the trackers disagree: [link_size](../link_size).)

## Registration
17 of 19 sections were within 0.3 m (median per section). One came out broken (3.7 m) and one was 1.7 m and 9 degrees off without any warning.

## Placement (`auto_place`)
| | Pairs | Placed right | Refused | Placed wrong |
|---|---|---|---|---|
| Same video, reference known, first search | 15 | 4 | 11 | 0 |
| Different videos of look-alike corridors, judged by eye | 8 | 0 | 7 | **1**, now 0 |

- Placed right: median error 0.6 to 1.3 m, up to 3.4 degrees. Most refused pairs are neighbours that walk on in the same direction and share
  hardly any view, so refusing is right.
- **The wrong one (13d and 17c)**: 80 matched points, 24 images, 59% agreed, all above the limits. The matches sat on an exit sign,
  in one video above a glass door, in the other in the middle of a corridor. Now 33% agree, and the second search refuses it too (32%).
- **Nearly wrong (17b and 17c)**: the same door repeats along the corridor. The best position was 10.2 m off with 198 points and 30
  images. Only the test for a second place that fits as well stopped it (143 of 198 points). Do not loosen that test.
- **Still open (13a and 13f)**: the second search finds the right place, but 13f is bent (its first third is turned by up to 22 degrees),
  so its start ends up 10.9 m off. The same with and without the change. A warning for bent
  sections came later: `../bent_section`.

## What changed
1. `rigid_align.MIN_SPAN`: image pairs whose matches spread over less than 0.03 x focal length do not vote.
2. `pair_verify._with_path`: "up" now also uses that people walk level. Before, up came only from the camera's sideways axis, and a
   phone rolls with every bend. Not used on stairs or for corrections under 2 degrees.

| | Before | Now |
|---|---|---|
| Tilt, median of the 17 usable sections | 4.1 degrees | 1.7 degrees |
| Size within 10% / 15% of the reference | 5 / 10 of 17 | 8 / 12 of 17 |
| `apt0` (`../first_search`): placed, no right place but placed | 11 of 12, 0 of 5 | 11 of 12, 0 of 5 |

**Worse in one**: 19d, on a bridge above a hall, went from 0.85 to 0.31 times the size, because the floor of the storey below is now
found. Other wrong sizes: no floor in view (13f, 2.0 times), a tall hall (16c, 0.17), stairs (19e, 0.53).
Later the same day: 19d and 19e are right again, 13f and 16c are flagged as a guess (`../floor_path`).

## Limits
Two buildings, short sections, few images. The 0.03 was chosen on the pair it repairs; the known flat only shows that it does no harm.
The wrong placement was judged by eye, since the two videos share no reference. The second search ran on 6 pairs only. Pairs of the
broken sections were left out.

## Repeat
Unpack the ADVIO zips to `z/<n>/`, then from that folder: `clips.py`, `floorsplat run` (extract, register) on `w/p`, `register_eval.py`, `pairs.py first`.
