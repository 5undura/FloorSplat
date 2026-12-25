# With a floor plan: which way round, and along which corridor (2026-12-25, CPU only)

**Result: on 160 made-up corridor sections with a poor plan, placement by captured room put 149 right instead of 59, and 1 wrong without a warning
instead of 63. On five real sections (SlugTrails) it did not place more right (1, before 2), but every wrong one now has a warning (before, none of
the 3); one of those warnings comes from a limit added after seeing these sections.**

## What was wrong
On SlugTrails (`../slugtrails`) 12 of 14 sections were wrong on the plan, 8 without a warning. `placement.room_hint` tried 4 turns, each from one start (middle of the
cameras on the middle of the captured rooms) and with one size, and compared with the walls of the captured rooms only.
- Two captured corridors, one registered: the start lies between the two, so the walk slid onto either, often the wrong one (90 degrees).
- A straight corridor: its own box looks the same turned by 180 degrees. The side openings that tell the ends apart were not looked at.
- It noticed only rivals among those 4 results, never another corridor, and wrote it to the log only, not to the report.

## What changed (`placement.plan_search`)
Every position on a 0.3 m grid that keeps the cameras in the captured rooms x 4 turns x 13 sizes (one size when it is known), compared with **all** walls of the plan. The best
six of each turn are then refined. Merge warns when another placement (over 1.5 m or 15 degrees away) scores within 0.05, and names it, or when less than half of
the wall points are on plan walls. Joined groups (`group_to_plan`) use the same search.

## Made-up floors
`simulate.py`: a long corridor with 2 to 4 side corridors, sometimes closed to a ring. Straight = one corridor, corner = two, part = two captured but
only one registered. Size guess 0.8 to 1.1 of the true size; plan off by up to 5% per axis, a third of the wall without points, recesses the plan does not
have, a third of the points stray. The table is floors 200 to 239. They are not fully fresh: 139 of these
sections had been run once before the last two changes (see SlugTrails below). Right = within 2 m and 10 degrees.

| 160 sections | Right, no warning | Right, warned | Wrong, warned | Wrong, no warning |
|---|---|---|---|---|
| before | 24 | 35 | 38 | 63 |
| now | 96 | 53 | 10 | **1** |
| now, half of the other corridors missing from the plan | 79 | 60 | 20 | 1 |

- By kind, before to now: straight 34 to 50 of 56, corner 22 to 55 of 55, part 3 to 44 of 49. 0.1 s before, about 3 s now per section.
- Rooms off a corridor (`../plan_group/simulate.py`, seeds 1 to 8, noisy, 32 sections, start size 0.75 to 1.3 times off): each alone up to 10.2 m off
  before, at most 0.12 m now. Joined groups: at most 0.11 m (before 0.09 m), 4 to 7 s instead of 18 to 29 s.
- The one silent mistake: a straight corridor turned by 180 degrees with a clear lead (0.65 against 0.47).

## SlugTrails E2_2, once more
**No longer a held-out test**: the fault was found on it. Five of the eight walk sections, those registered here. The plan is plain corridor boxes. Captured room alone, no images
(`slugtrails.py`; horizontal error against the reference, `slugtrails.py` of the old code gives the first columns).

| Section | Before | Warned | Now | Warned |
|---|---|---|---|---|
| a (one corridor) | 1.3 m | in the log | 0.7 m | yes |
| b (lobby and hall) | 1.6 m | no | 7.4 m, 180 degrees | yes |
| d (two, one registered) | 20.0 m, 90 degrees | no | 5.7 m, 180 degrees | yes |
| f (lobby) | 4.3 m, 180 degrees | no | 5.7 m | yes, poor fit |
| h (two, one registered) | 15.0 m, 90 degrees | no | 6.7 m, 90 degrees | yes |

**The poor-fit warning and the size cost (`POOR_FIT`, `SIZE_COST`) were added after a first run on these sections.** In that run f was wrong without a warning (5.8 m) and the sizes were
0.68 to 1.02 of the true size; a was 0.2 m, h 2.5 m. So the warning on f is not independent evidence. On the made-up floors the poor-fit limit of 0.5 never came up: right sections had 0.54 or
more, but wrong ones 0.56 or more, so it raises no false alarm there and catches nothing there either.

**Why it stays wrong there**: laid on the reference, only 7% (b), 16% (f), 41% (d) and 45% (a) of the wall points are within 15 cm of a wall of this plan, and d, f and h
walked about 10 m of their corridors. Plain boxes do not show the doors, recesses and lobby walls that the camera saw, so the plan cannot decide it. The size also drifts there (0.81 to 1.01 of the true size).

## The right section that was thrown out (BE_2 b): a bug
b had joined a correctly, then c joined b at a look-alike corridor. The group was laid on the plan with c in it, which pulled it off, so b was outside its captured room as well
and both were taken out in one go. Now only the section without which the others fit is taken out, and the rest is laid on the plan again
(`tests/test_group_to_plan.py` fails with the old code). Not run again on BE_2 itself.

## Not used
- **Order of filming**: sections are separate videos and the order of captured rooms carries no meaning in the program.
- **A new "start room" setting**: a drawn route already says where the video starts (two clicks for a straight corridor); the warning points to it.
- **Images against neighbours**: already come first (`merge.room_hint_images_first`). Trying the named alternatives as starts for the image search was not tested.

## Limits
Made-up floors have right angles, straight walls and openings that are where the plan has them. The real check is five sections of one floor. How often the poor-fit warning comes
up in furnished rooms is not measured.

## Run
```
python simulate.py 200 40 new hard | python count.py        # old: the same script in a checkout of e9ccda6
python slugtrails.py E2_2 E2_2_walk/p                       # in the ../slugtrails work folder, after register
```
