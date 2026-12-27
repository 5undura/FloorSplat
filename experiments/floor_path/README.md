# Is that really the floor? Size check under the walked path (2026-12-24, CPU only)

**Result: on 35 public corridor and stair sections, sizes wrong by more than 1.3 times without a warning went from 8 to 0. The size
itself improved less: within 10% in 14 instead of 12, within 15% in 23 instead of 20.** The known flat stays the same.

## Why it was wrong
Without a measured length, a section's size comes from the camera height above the floor. The floor search looks at all points, so
it took the storey below a bridge, the foot of a stair, or the ceiling mirrored in a polished floor, and gave no warning.

## What changed (`colmap/scale_cue.py`)
1. `path_floor`: only points steeply under the walked path count (sideways at most half their depth). The path is cut into 30 parts
   with one vote each. A bridge hides the hall under it there, and depth below the path itself also works on stairs.
2. The floor found as before is kept if this level agrees within 1.25 times. If the level is clear but elsewhere, the level is
   used. If nothing confirms the floor, the size is marked `size_unsure`, and the log, merge and qa say so.
3. `mirror_floor`: if most points below some height have a twin at the same place above it, they are reflections and are left out.
   Walls alone look mirrored about any height, so a clear floor below without twins cancels this.

## Numbers
Factor = size given / reference size, as if the camera had been at the assumed 1.4 m.

| ADVIO, 35 sections | Before | Now |
|---|---|---|
| Within 10% / 15% | 12 / 20 | 14 / 23 |
| Over 1.3 times off without a warning | 8 | **0** |
| Worst without a warning | 4.1 times | 1.27 times |
| Worst of all | 6.6 times | 6.6 times (warned, both) |
| Warned, of these less than 1.2 times off | 4, 1 | 9, 4 |

| Known cases | Before | Now |
|---|---|---|
| 19d, bridge above a hall | 0.32 | 0.87, warned |
| 19e, stairs | 0.53 | 0.98 |
| 13f, no floor in view (2.0 in `../corridor`, registered again here) | 0.68 | 0.68, warned |
| 16c, tall hall | 0.15, warned | the same |

| `apt0` (`../floor_size`) | Before | Now |
|---|---|---|
| 31 stretches within 10%, its own script | 26 | 26 |
| 10 separate sections within 10% | 9 | 9 |
| All 41, 5 / 15 / 40% of the points mirrored (simulated), within 10% | 15 / 14 / 5 | 37 / 37 / 37 |
| The same, over 1.3 times off without a warning | 12 / 12 / 15 | 0 / 0 / 0 |

ADVIO with 40% mirrored: over 1.3 times off without a warning 3, before 19.

## Which limits were chosen on what
- Cone, votes, 1.25 and the mirror share (0.65): on `apt0` and the first 9 ADVIO sections. The rule for open bridges: on 19d alone.
- Two mirror rules came later, after 15a (video 15) and a made-up test room had shown false mirrors.
- Nothing was changed after that. 12 sections were first looked at then (8 from videos 5, 9, 11, 14, 15): over 1.3 times off without
  a warning 0, before 3. Within 10% 3 and within 15% 7, the same as before.

## Tried and left out
Step length from the bobbing of the camera: about 0.5 to 0.7 m on steady walks, but often 0.1 to 0.4 m when people stop, turn or film slowly.
On the registered sections it was not reliable enough even to warn.

## Limits
- A warning does not repair the size: 16c and 5d (0.24) stay far off. `scale.known_length` does.
- The real camera height is not known, so 10 to 20% may come from the assumed 1.4 m.
- The mirrored floors are simulated. The first real one (SlugTrails PS_2, 12-27) was missed: too few mirrored points for `mirror_floor`, but the ceiling lamps in the floor were the clearest level. Fixed, see `../slugtrails`.
- 3 of 38 sections were left out because their registration was broken (over 0.6 m).

## Data and repeat
[ADVIO](https://github.com/AaltoVision/ADVIO) videos 5, 9, 11 and 13 to 19 (licence CC BY-NC 4.0: only measured with, nothing of it is in
this repository). Cut and register as in `../corridor` (for the videos not listed there: four clips of 20 s, evenly spread from second
4 on), then `measure.py` in the same folder.
