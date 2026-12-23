# With a floor plan: join by images first, then place the group on the plan (2026-12-23)

**Result: in 28 simulated runs, sections joined first and placed on the plan together landed within 0.11 m. The same sections
placed one by one in their captured rooms, as until now, were up to 10 m off.** Simulated only: the images are assumed to have
joined the sections correctly. Not yet run on the validation building.

## Why
On the validation building the run with a floor plan was worse than the one without (22.87 against 24.96 dB,
`experiments/results/2026-12_paper.md`). With a plan, merge placed every section alone in its captured room and never searched
for the others by images. A single room fits its rectangle in up to four directions, and its size was a guess from the camera
height, so corridor1 ended up turned 180 degrees and the rooms 4 to 5 m off. Without a plan, images put corridor1, room4 and
room5 within 0.3 m.

## What changed
`merge.room_hint_images_first` (on): the image search used without a plan runs first. Then `placement.group_to_plan` finds one
turn, size and shift for the whole joined group: points on plan walls, and every camera in its own captured room. A section that
images put outside its captured room (a look-alike door) is taken out again. Rooms no image joined are still placed alone.

## Numbers
`simulate.py`: a 20 m corridor with 3 or 4 rooms of random width, depth and door, plan off by up to 4% per axis, start sizes
0.75 to 1.3 times off, turned at random. Error = median horizontal camera distance per section.

| Runs | Alone: median of all sections, worst | Group: worst section |
|---|---|---|
| 12 (corridor + 3 rooms, clean points) | 1.22 m, 10.2 m | 0.10 m |
| 8 (corridor + 3 rooms, 6 cm noise, a third stray points) | 2.17 m, 9.7 m | 0.11 m |
| 8 (corridor + 1 room, same noise) | 2.03 m, 10.1 m | 0.06 m |

- The turn was clear in all 28: the next best direction scored at least 0.7 lower.
- 6 to 13 s per building.

## Limits
Right-angled building, rooms on one side of one corridor, half of the runs without doors in the plan (they matter only for
"alone"). A plan with wrong rooms or a wrong captured room was not simulated.
