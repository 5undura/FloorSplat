# Size from the camera height in handheld videos (2026-12-24, CPU only)

**Result: on a real furnished flat the size was within 10% in 26 of 31 stretches, before in 12. The worst error went from 3.2
times to 1.16 times.** Not yet run on the validation building, where room3 and room6 started 1.4 to 1.8 times off.

## Why it was wrong
Without a measured length, a section's size comes from the camera height above the floor, assumed 1.4 m. The floor was searched
as a peak in the height of points below their own nearest camera. A hand moves the camera up and down (1.32 to 1.66 m here), which
smears the floor, and tables make a stronger peak. No floor at all = size guessed from the camera step, 1.7 to 3.2 times too large.

## What changed (`colmap/scale_cue.py`)
1. The old search runs first and is kept if at most 12% of the points lie under what it found. Here right floors had up to 8%,
   tables 18% or more.
2. Otherwise `floor_plane`: the lowest strong plane within 6 degrees of level, measured in one frame, not per camera.
3. If that plane is weak and mostly the lower edge of the walls, there is still "no floor", but the size guess comes from it.

## Numbers
`measure.py` on BundleFusion `apt0` (data, registration and licence: `../rigid_align`). True size and camera height come from the
sensor. Factor = size given / true size, as if the assumed height were the true one (it was 1.37 to 1.57 m).

| | Before | Now |
|---|---|---|
| 31 stretches of 560 or 1,400 frames, within 10% | 12 | 26 |
| Worst | 3.2 times too large | 1.16 times |
| 10 sections registered on their own, within 10% | 1 | 9 |

Simulated corridor and room (not in the repository): unchanged where the old way was right, right in 4 cases where it found no floor (camera
moved by hand, few floor points, 6 degrees of tilt). **Still wrong: a mirror-like floor.** With 10 to 20% or more of the wall and ceiling points
mirrored under the floor, both ways give 2.8 times.
Later the same day: solved in simulation, see `../floor_path`.

## Limits
One flat, one walk, stretches overlap, and the limits (12%, 3%) were set on the same data. The camera height itself is still assumed:
a person who films at 1.6 m gets a building 12% too small. A tape-measured length (`scale.known_length`) stays the better way.
