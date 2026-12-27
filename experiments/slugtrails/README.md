# A second building from public data: SlugTrails (2026-12-24, CPU only)

**Result: on two floors of two university buildings, one walk per floor cut into 14 corridor sections, placement without a floor plan put
1 of 12 sections right, 1 wrong (18.8 m, without a warning) and left 10 beside the others with a warning. With a floor plan 2 of 14 were
right.** Nothing was tuned on this data: it is a held-out test, no limit was changed because of it and the failures stay as they are.

**Again on 2026-12-26 with the program changed since (no longer held-out): without a plan 2 right, 8 left out, 2 wrong, both with a warning. With a plan 1 of 14 right, nearly all too small;
after a fix made because of this result **6 of 14** (before: 2). No wrong place goes without a warning any more (before: 1 and 8). [Details](#again-with-the-program-of-2026-12-25-written-down-before-measuring)**

## What this is, and is not
- One continuous walk per floor, cut into sections afterwards. **That is easier than filming every section separately**: same camera, same
  minute, same light, same people. It says nothing about videos from different days or phones.
- The camera is a pair of glasses (Project Aria, wide-angle image already undistorted by the authors), not a phone held for scanning.
- The people recording stood still every 5 to 15 m and turned a full circle. A phone capture for FloorSplat would not. So there are two arms:
  *as recorded* (one floor, registration only) and *walk* (those turns left out). **The walk arm was added after the first
  sections of the as-recorded arm had come apart.**

## Data
[SlugTrails 1.1](https://huggingface.co/datasets/Head-inthe-Cloud/SlugTrails) (Cheng and Manduchi, [arXiv 2609.19876](https://arxiv.org/abs/2609.19876)),
licence CC BY 4.0, no sign-up. Used: undistorted RGB video, camera poses, turn labels and the floor plan of BE_2 and E2_2. Nothing of it is
in this repository. The reference is Aria's own SLAM trajectory fitted to the floor plan by the authors, not a survey of the poses. We found no accuracy
figure; single sections agree with it to 0.02 to 0.37 m, so differences below that mean nothing. Heights in it are close to constant.

## Sections
- One per corridor, 43 to 148 s of recording, chosen on the walked path alone before anything was registered (`clips.py`); 6 to 25 s are dropped between them.
- Walk arm: the labelled turns are left out until the camera looks the way it did before. In the two sections checked the view then jumps by at most 14 degrees and 0.16 m.
- Middle 1272 of 1408 px, so the black fisheye corners are gone without a mask; 1000 px, 92 degrees.
- Default settings. No splats were trained: `brush_stub.py` stands in for Brush, so merge and link run as usual on the COLMAP points.

## Registration, each section alone
| | Sections | 90% or more of the images in the model | Parts more than 0.5 m off inside the model | Median error of the others |
|---|---|---|---|---|
| BE_2, as recorded | 6 | 2 | 3 (d, e, f) | 0.05 to 0.08 m |
| BE_2, walk | 6 | 1 | 2 (b, e) | 0.04 to 0.09 m |
| E2_2, walk | 8 | 6 | 1 (e, 0.7 m at most) | 0.02 to 0.32 m |

- **Worst case, BE_2 b**: 339 of 339 images registered and no warning, but the last 9 s (77 images, walking back out of a dead end) sit in the
  same corridor turned by 180 degrees, 17 m off. Three more runs with other seeds gave the same (`repeat.py`). `diagnose` warns about it now (`../silent_fold`).
- Sections come apart where the walker turns: at the standing turns as recorded, at the corners and dead ends in the walk arm.
- **One run is not a verdict.** BE_2 c as recorded got 169 of 829 images and failed; the same features and matches later gave 781 in three more runs out
  of three (one or two mapper threads). The table has the later run. The walk arm hardly moved: b, c, d and e with three other seeds each gave models of the
  same size, but between 1 and 51 misplaced images in e. So these runs do not prove that the standing turns alone are to blame.
- Size guess without a tape measure (walk arm): 0.80 to 0.98 of the true size, median 0.90. The guess assumes a camera at 1.4 m;
  glasses sit higher (how high is not in the data). 4 of 14 sections were flagged as unsure, all in BE_2.

## Placement
For the paper: *"SlugTrails, two floors, one continuous walk per floor cut into corridor sections with standing turns removed; reference
= Aria SLAM fitted to the floor plan"*.

| | Sections to place | Right | Left out, with a warning | Wrong | of these without a warning about the position |
|---|---|---|---|---|---|
| No plan, first search (60 images) | 12 | 1 | 11 | 0 | |
| No plan, first and second search (150 images) | 12 | 1 | 10 | 1 | 1 |
| With plan (`room_hint_images_first`) | 14 | 2 | 0 | 12 | 8 |

Right = median within 2 m and 10 degrees. The first section of each floor sets the frame, so without a plan it does not count.

| Section | No plan: against the section it joined | With plan (horizontal) |
|---|---|---|
| BE_2 b | right, 0.69 m, 0.2 degrees, size x1.05 (its folded end 18.9 m) | 7.2 m, 180 degrees, flagged |
| BE_2 c | **wrong, 18.8 m, 1 degree, size x0.98** | 9.2 m, 90 degrees |
| BE_2 a, d, e, f | a sets the frame, d e f left out | 16.3, 11.9, 8.2, 23.7 m, all 90 degrees |
| E2_2 a, b | a sets the frame, b left out | **right**: 1.3 and 1.6 m, 2 degrees |
| E2_2 c | left out | 5.0 m along the corridor, 3 degrees, flagged |
| E2_2 e, f, g | left out | 30.5, 4.3, 17.3 m, 180 degrees; e and g flagged, f not |
| E2_2 d, h | left out | 20.2 and 15.0 m, 90 degrees |

- **The wrong one (BE_2 c)**: the second search matched the end of one corridor to a look-alike one. 17 of 17 images agreed, residual 0.7 cm;
  52% of the matches agreed (limit 50%) and the next best place had 15 votes against 37. Close to both limits, but above them.
- **Leaving out was mostly right**: of the pairs on both floors only 6 have registered cameras within 5 m of each other that look the same way.
- **A gap in the method**: sections only ever join the group of the first one. On E2_2 the first section touches no other, so the
  others were never tried against each other. The four pairs that share a view, tried alone (`pairs.py`): b and f right (0.13 m, 0.8 degrees, size x1.01), three refused.
  Built in since: `../place_pieces`. For that change E2_2 is no longer held-out data.
- **With the plan** the images joined a, b and c of BE_2; the check that a section stays in its captured rooms then threw out b and c, the right one and the
  wrong one. What is left is placement by captured room alone. It goes wrong when a section covers two corridors and only one of them registered (put
  along the other one, 90 degrees), and in straight corridors, which fit both ways round (180 degrees). The rooms were corridor boxes read off the plan (`plan.py`), no doors.

## Link
| Start | Before | After |
|---|---|---|
| E2_2 b and f (joined right) | 0.30 m, 0.8 degrees, size x0.99 | 0.31 m, 0.8 degrees, size x0.99, no warning |
| BE_2, all six: b against a | 0.69 m, size x1.05 | 3.81 m, size x1.27 |
| BE_2, all six: c against b | 18.8 m | 19.7 m |

Link does not repair a wrong start or a folded section: on BE_2 it made things worse, and said so with 12 warnings. On the good pair there was nothing left to gain
within what the reference can show. Link was stopped on E2_2 as a whole (nothing joined) and with the plan (starts wrong).
Follow-up on the reason, with a fix and a new warning: [link_trust](../link_trust).

## Again with the program of 2026-12-25 (written down before measuring)
What the changes made since give end to end. The first measurement (2026-12-24) used commit `1a035c2` or shortly before; this one started with `7724726` and ended with `615d90e`. The old values above stay.

- Same 14 sections, same turns left out, same clips, same reference, same rule: **right = median within 2 m and 10 degrees** (horizontal with a plan). No limit is changed because of the result.
- The changes that can matter here (as planned; (2) was changed again during the test, see below): (1) `gather_parts` brings back the part of a video outside the largest model, (2) 60% of the matches must agree (was 50%), (3) sections that
  touch each other but not the first one form a piece of their own, (4) the plan search tries every place, turn and size and warns when another fits as well, (5) link: sections with few
  shared points no longer pull, one focal length per camera, (6) checks for bent and misplaced parts.
- **This is no longer held-out data**: (1), (2) and (3) were developed or checked on these two floors. The result says what the changes do on the cases they were made for, not how often they help elsewhere.
- Registration: the finished models of a, b, d, f, h of E2_2 and all of BE_2 are reused; where images are missing, the register step runs on them again with only the mapping replaced
  (`again.py`). E2_2 c, e, g were not kept and are registered anew, so they may differ from the first run by chance.
- Expected from `../partial_room`: BE_2 a, c, f and E2_2 d, h get longer, BE_2 e and d stay. A longer section spreads the images picked for the search differently, so joins can be lost as well as won.
- In a piece of its own the section that sets its frame counts as left out with a warning (it is beside the others), the ones joined to it are judged against it. Without a plan the first section of each floor does not count, as before.
- With the plan: the plan is added to a copy after registration, as before; no route.

### Registration
| Section | Images in the model, before | Now | More than 0.5 m off, now | Median error of the others |
|---|---|---|---|---|
| BE_2 a | 432 of 564 | **563** | 0 | 0.08 m |
| BE_2 b | 339 of 339 | same | 77, folded as before | 0.04 m |
| BE_2 c | 183 of 470 | **339** | 0 | 0.08 m |
| BE_2 d | 279 of 355 | same, not tried: wrong itself | 52 | 0.24 m |
| BE_2 e | 169 of 362 | same, larger model refused | 0 | 0.02 m |
| BE_2 f | 329 of 584 | **584** | 0 | 0.14 m |
| E2_2 a, b, f | 497, 210, 120, all | same | 2 single images in a | 0.12, 0.32, 0.08 m |
| E2_2 d | 132 of 221 | **220** | 0 | 0.05 m |
| E2_2 h | 104 of 272 | **124** | 0 | 0.03 m |
| E2_2 c, e, g | registered anew | 500, 563, 383, all | e: 27 images scattered (up to 47 m) | 0.14, 0.31, 0.05 m |

Ten of 14 sections now have 90% or more of their images (before: 7).

### Placement without a plan
The limit was changed once more during this test: refusing below 60% had not held up on unseen floors (`../false_joins`). Since `615d90e` a place the
vote accepts is used from 50% again, with a warning below 70%; attaching images one by one stays closed below 60%. All values are for that program, on the pair results saved before.

| BE_2 | 2026-12-24 | 60% limit (in between, not in use) | Now | Why it differs |
|---|---|---|---|---|
| a | sets the frame | same | same | |
| b | right, 0.69 m | right, 0.39 m | **right, 0.39 m, 0.7 degrees**, warned: 24% agree (its folded end still 19.0 m) | a is longer now, or chance: one run each. New warning |
| c | **wrong, 18.8 m, no warning** | left out | **wrong, 18.8 m, warned: 54%** | the warning. Its 156 images more did not help |
| d | left out | left out | **wrong, 32.8 m, 91 degrees, warned: 56%** | worse, cause not isolated. The two do not touch. `../false_joins` got a wrong join of the same pair (32 m) with the shorter a too, so the longer a is not the reason |
| e, f | left out | left out | left out | f has all its images now, but touches no other section |

| E2_2 | 2026-12-24 | Now | Why it differs |
|---|---|---|---|
| a | sets the frame | same | |
| b | left out | left out, but as one piece with f | sections that touch each other but not the first one are tried now |
| f | left out | **right, 0.16 m, 0.7 degrees, size x1.00** (against b), no share warning | the same |
| c, d, e, g, h | left out | left out | d and h have more images now, but touch no other section |

| No plan, both floors | To place | Right | Left out, with a warning | Wrong, with a warning | Wrong, without one |
|---|---|---|---|---|---|
| 2026-12-24 | 12 | 1 | 10 | 0 | 1 |
| Now | 12 | **2** (one of them warned) | 8 | 2 | **0** |

One more right, one more wrong, and no wrong one goes unnoticed. The part of the videos brought back led to no right join here.

### Placement with the plan
| BE_2 | 2026-12-24, horizontal | Now, horizontal | Turned by | Size against the truth |
|---|---|---|---|---|
| a | 16.3 m, 90 degrees | 2.4 m, warned | 2 degrees | x0.67 |
| b | 7.2 m, 180 degrees, warned | 5.5 m, warned | 2 degrees | x0.69 |
| c | 9.2 m, 90 degrees | 3.0 m, warned | 0.4 degrees | x0.57 |
| d | 11.9 m, 90 degrees | 11.1 m, warned | 89 degrees | x0.52 |
| e | 8.2 m, 90 degrees | 10.5 m, warned | 1 degree | x0.68 |
| f | 23.7 m, 90 degrees | 4.7 m, warned | 0.8 degrees | x0.68 |

- **Still 0 of 6 right, but all 6 now carry a warning about the position (before: 1), and 5 of 6 are turned the right way (before: 0).** What fails now is mostly the size.
- The turns came right with the plan search (every place, turn and size) and the longer sections; this run does not separate the two.
- **The size of the joined group is passed on to the others.** a and b together were shrunk to 0.75 by the plan search, on 44% of the wall points and with "fits nearly as well moved along". Merge then takes 0.75
  as the camera height of all sections (1.05 instead of 1.4 m, `merge.py`, `room_hint_cam_height`) and places the rest again. In the first round, before that, c, d and f had
  1.03, 1.01 and 1.00 times the true size, and d stood at another turn. Not changed here.
- The wrong image joins of c and d were thrown out by the check that a section stays in its captured rooms. The right one (b) stayed.
- Adding the plan to a project whose merge is finished does not make merge run again (`stages to run (0)`): `--rerun merge` is needed. Here merge was started afresh on the saved pair results.

| E2_2 | 2026-12-24, horizontal | Now, horizontal | Turned by | Size against the truth |
|---|---|---|---|---|
| a | **right, 1.3 m**, 2 degrees | **9.3 m**, warned | 2 degrees | x0.63 |
| b | **right, 1.6 m**, 2 degrees | **7.4 m**, warned | 2 degrees | x0.62 |
| c | 5.0 m, 3 degrees, warned | 13.7 m, warned | 3 degrees | x0.62 |
| d | 20.2 m, 90 degrees | **right, 1.8 m**, warned | 3 degrees | x0.64 |
| e | 30.5 m, 180 degrees, warned | 2.4 m, warned | 2 degrees | x0.88 |
| f | 4.3 m, 180 degrees | 5.9 m, warned | 2 degrees | x0.62 |
| g | 17.3 m, 180 degrees, warned | 12.4 m, warned | 180 degrees | x0.62 |
| h | 15.0 m, 90 degrees | 2.1 m, warned | 3 degrees | x0.65 |

- **Worse for a and b, which were right before.** The same thing as on BE_2: b and f, joined by images, are shrunk to 0.69 on 30% of the wall points, and the others are placed again with a camera height of 0.97 m.
  In the first round a had 1.01 times the true size. On 2026-12-24 nothing was joined on this floor, so there was no group size to pass on. So a right image join (b with f) made the floor worse.
- Better: d right, e and h just over 2 m, 7 of 8 turned the right way (before: 3).
- Seen as well: the size differences are reported (ceiling height 28%, corridor width 40% apart), but not their cause.

| With the plan, both floors | To place | Right | Left out | Wrong, with a warning about the position | Wrong, without one |
|---|---|---|---|---|---|
| 2026-12-24 | 14 | 2 | 0 | 4 | 8 |
| Now | 14 | 1 (warned) | 0 | 13 | **0** |

**12 of 14 sections are now turned the right way (before: 3), but 13 of 14 are too small, 0.52 to 0.69 times the true size.** All 14 carry a warning, so the warning no longer
tells right from wrong here. The size passed on from a joined group was looked at next, see below.

### With the plan, after the fix (2026-12-26, written after seeing the result above)
In both groups the program knew that the place on the plan was not certain (44% and 30% of the wall points, "fits nearly as well moved along") and passed the size on all the
same. Now the size of a group is only passed on when its place is certain by the limits that were already there (`placement.UNCLEAR`, `placement.POOR_FIT`); no new number.
Merge run again on the same saved pair results:

| Section | Before the fix, horizontal | After, horizontal | Turned by | Size against the truth | Warned about the position |
|---|---|---|---|---|---|
| BE_2 a, b (the group) | 2.4 and 5.5 m | same | 2 degrees | x0.67, x0.69 | yes |
| BE_2 c | 3.0 m | **right, 0.21 m** | 0.3 degrees | x1.02 | no |
| BE_2 d | 11.1 m | **right, 0.21 m** | 1 degree | x1.01 | no |
| BE_2 e | 10.5 m | 7.6 m | 1 degree | x0.70 | yes |
| BE_2 f | 4.7 m | **right, 0.49 m** | 0.9 degrees | x0.99 | no |
| E2_2 a | 9.3 m | **right, 0.65 m** | 2 degrees | x1.01 | yes |
| E2_2 b, f (the group) | 7.4 and 5.9 m | same | 2 degrees | x0.62 | yes |
| E2_2 c | 13.7 m | **right, 0.73 m** | 3 degrees | x1.06 | yes |
| E2_2 d | right, 1.75 m | **right, 0.48 m** | 4 degrees | x0.90 | yes |
| E2_2 e | 2.4 m | 2.7 m | 2 degrees | x1.00 | yes |
| E2_2 g | 12.4 m | 17.4 m | 180 degrees | x0.95 | yes |
| E2_2 h | 2.1 m | **39.4 m, worse** | 90 degrees | x0.84 | yes |

| With the plan, both floors | To place | Right, no warning | Right, warned | Wrong, warned | Wrong, without one |
|---|---|---|---|---|---|
| Before the fix | 14 | 0 | 1 | 13 | 0 |
| After | 14 | **3** | **3** | 8 | **0** |

- **The fix was made on these two floors, so this is not a held-out result.** Two floors, one run each.
- E2_2 h is worse: it registered only 124 of its 272 images and fits four ways on the plan.
- Still open: the groups themselves are placed too small (four of the eight wrong ones), so images that join two sections rightly (b and f) still lead to a wrong place on the plan.

### Link
Not measured again: the runs were stopped when this test was closed.

## Held-out: one size for all sections (written down before any placement)
On BE_2 and E2_2 the sections of a floor all needed nearly the same change of size (one person, one camera height). The idea under test: all sections vote for one common size
instead of each choosing its own on the plan. It was found on those two floors, so it is tested on others.

- **Floors**, in this order: PS_2 (another building), BE_0, E2_3, BE_1 (other floors of the two known buildings). 26 sections, clips as in `clips.py`, walk arm. If time runs out, the later ones are left out.
- These floors were used before, without a plan: for the 60% limit (`../false_joins`) and for bringing images back (`../partial_room`). Never with a plan.
- **Plans**: corridor boxes read off the CAD walls and the boxes each section walked through (`plan.py`), decided from the CAD and the walked path alone and committed before any placement with a plan.
- **Compared**: the program at `96f1aa4` (old) and the program with the common size (`6d36724`, named before any floor was placed), on the same registrations and the same saved pair results.
- **Right** = median within 2 m horizontally and 10 degrees. Reported: right, wrong, wrong without a warning about the position, and the size against the truth of every section.
- Also reported: the voted size, the size voted when each section in turn is left out, and the size that would have been right (median over the sections of true size / guessed size).
- No limit is changed because of the result. The outcome is reported whichever way it goes.

### Result (2026-12-27): the common size did not place more sections right
| With the plan | Sections | Right, old | Right, new | Wrong without a warning, old | new | Right without a warning, old | new |
|---|---|---|---|---|---|---|---|
| PS_2 | 6 | 3 | 3 | 0 | 0 | 0 | 0 |
| BE_0 | 5 | 2 | 3 | 2 | 0 | 2 | 0 |
| E2_3 | 7 | 3 | 3 | 0 | 0 | 0 | 0 |
| BE_1 | 8 | 6 | 6 | 0 | 0 | 6 | 2 |
| **All** | **26** | **14** | **15** | **2** | **0** | **8** | **2** |

| Vote | Size voted | With one section left out | Right size (median) | Used |
|---|---|---|---|---|
| PS_2 | 1.0 | 1.0 six times | d, e, f: 1.11, 0.99, 1.00; **a, b, c: 3.23** | yes |
| BE_0 | 1.174 | 1.0, 1.174 four times | 1.12 (e is folded, left out) | no, hangs on a |
| E2_3 | 1.174 | 1.127, 1.127, 1.174, 1.174, 1.271, 1.271, 1.221 | 1.14 | yes |
| BE_1 | 1.127 | 0.819, 1.127 seven times | 1.14 | no, hangs on c |

Horizontal error, size against the truth (180 = turned round):

| Section | Old | New | | Section | Old | New |
|---|---|---|---|---|---|---|
| PS_2 a | 9.0 m, x0.31 | same | | E2_3 d | 2.5 m, x0.96 | **right, 0.17 m, x1.01** |
| PS_2 b | 7.6 m, x0.20 | 6.6 m, x0.29 | | E2_3 e | right, 1.2 m | right, 1.5 m |
| PS_2 c | 12.6 m, x0.20 | 11.1 m, x0.29 | | E2_3 f | 5.3 m, x0.99 | 5.2 m, x1.00 |
| PS_2 d | right, 0.23 m, x1.02 | right, 0.47 m, x0.89 | | E2_3 g | 8.0 m, 180 | 3.2 m, x1.03 |
| PS_2 e | right, 0.08 m, x1.00 | right, 1.10 m, x0.87 | | BE_1 a | right, 0.82 m | right, 0.75 m |
| PS_2 f | right, 0.18 m | same | | BE_1 b | right, 0.66 m | same |
| BE_0 a | 5.5 m, x0.61, no warning | **right, 0.31 m, x1.02** | | BE_1 c | right, 0.81 m | right, 0.80 m |
| BE_0 b | right, 0.23 m | same | | BE_1 d | right, 1.65 m | right, 1.49 m |
| BE_0 c | right, 0.27 m | same | | BE_1 e | right, 1.76 m | right, 1.47 m |
| BE_0 d | 2.6 m, x0.69 | same | | BE_1 f | right, 1.35 m | right, 0.96 m |
| BE_0 e (folded) | wrong, no warning | wrong, warned | | BE_1 g | 13.2 m, 109 degrees | same |
| E2_3 a | right, 1.6 m | right, 1.1 m | | BE_1 h | 5.9 m, 91 degrees | same |
| E2_3 b (folded) | 21.8 m, 180 | 21.6 m, 180 | | | | |
| E2_3 c | right, 1.8 m, x0.83 | **4.4 m, 180, x1.01** | | | | |

- **Where the vote was used (PS_2, E2_3) 6 of 13 were right before and after**: E2_3 won d and lost c; on PS_2 d and e stayed right but got worse. The one section gained is on BE_0, where the vote was
  not used: there the size cost for joined groups, new as well, put a from x0.61 to x1.02.
- The votes of BE_0, E2_3 and BE_1 lie within 1 to 5% of the right size, so the idea is not wrong about the size. But most of what stays wrong has the right size already (turned round or slid along the corridor), or is folded.
- **The assumption fails on PS_2**: the sections do not share one size error there. a, b and c have a size guess 3.2 times too small. **The level taken for the floor lies 4.5 m under the camera; the real one, a clear peak of points, 1.7 m.**
  The floor is polished and mirrors the ceiling lamps; mirrored points lie that deep. Registration itself is fine (0.05 to 0.07 m). There was no warning about the size. No vote between 0.7 and 1.4 can repair that.
- **The new warning for groups that fit the plan poorly fires on nearly everything**: it covers the 2 wrong ones of BE_0 that went without, but also 6 right ones that had none. 13 of 15 right sections are warned about now, so a warning says little.

## A polished floor, and what is left of the common size (2026-12-27)
**Result: with the plan 26 of all 40 sections are right, with the program before the held-out test (`96f1aa4`) 20. All 14 wrong ones carry a warning. These six floors have all been
looked at now, so this is not a held-out result.**

| Right | PS_2 | BE_0 | E2_3 | BE_1 | BE_2 | E2_2 | All |
|---|---|---|---|---|---|---|---|
| `96f1aa4` | 3 of 6 | 2 of 5 | 3 of 7 | 6 of 8 | 3 of 6 | 3 of 8 | 20 of 40 |
| common size (`6d36724`) | 3 | 3 | 3 | 6 | 5 | 4 | 24 |
| **now** | **6** | 3 | 3 | 6 | 5 | 3 | **26** |

- **The common size is taken out again**, as the rules above say. On the two floors it was made on it had placed one section more than what is kept.
- Kept from it: the size cost for joined groups (BE_0 a, BE_2 a and b) and the warning for groups that fit the plan poorly. Of the 26 right sections 21 are warned about.
- BE_0 and BE_1 were not run again: the vote had not been used there. The other four were, with the vote off; PS_2 also with the next point, from `walls` on.
- **Polished floor** (`scale_cue.mirrored_ceiling`): the lamps of the ceiling, seen in the floor, were the clearest level under the path on PS_2 a, b and c. A mirrored ceiling lies as far
  under the floor as the real one is above it. So if a level nearer to the camera explains the deep one that way, with the floor seen on a quarter of the path and the ceiling too, it is
  the floor. The smaller of the two shares was 0.41 to 0.67 on those three and at most 0.07 on the 32 sections where the level was right.
  It also held on BE_1 d and BE_2 a (0.70, 0.36), where the wrong level had not been used. The limit of 0.25 was set on these sections.
- `floor.py`, 39 sections (BE_0 e is folded): size within 10% 34, before 31; over 1.3 times off 0, before 3, all without a warning. On PS_2 the three went from 9.0, 7.6 and 12.6 m off to 1.35, 0.26 and 0.17 m.

### Which place is the right one: what the candidates say
Each section alone on the plan (no images, 40 sections, size from above): the first candidate of `plan_search` is right for 23, one of the first three for 32, any for 34. The right one
is mostly less than 0.05 behind, so the plan of plain boxes does not decide it. The app now lets the user choose between the best six.
On E2_3 (sizes of `6d36724`) a right one is among them for 6 of 7 sections, for all six the first or second or third; the first alone is right for 3. b is folded, none fits.

**Tried and left out: the time between two recordings.** Who starts filming 10 s after the last clip cannot be far away. Candidates chosen together so that nobody walks faster than 1 m/s (plus 2 m):
24 to 26 right instead of 23, depending on how much it counts. With gaps 10 s longer than here nothing is left of it. The clips are cut from one walk, 6 to 36 s apart, so real recordings would hardly gain.

**Tried and left out: the real walls instead of plain boxes.** The same search, but wall points are compared with the lines of the CAD file (`maps/<floor>/walls.csv`) near the corridors.
Right = within 2 m. "Clear" = 0.05 ahead of the next place and fit of 0.5 or more.

| Walls | First right | One of first three | Any | Clear: right / wrong |
|---|---|---|---|---|
| boxes (as now) | 23 | 32 | 34 | 4 / 0 |
| CAD lines up to 0.6 m outside the boxes | 11 | 26 | 31 | 3 / 3 |
| CAD lines up to 1.5 m | 13 | 25 | 32 | 5 / 2 |
| CAD lines up to 5 m | 12 | 23 | 32 | 5 / 3 |
| boxes and CAD lines up to 0.6 m | 17 | 28 | 35 | 9 / 2 |
| CAD lines up to 0.6 m, minus the fit expected by chance | 15 | 26 | 31 | 4 / 3 |
| boxes, minus the fit expected by chance | 24 | 32 | 34 | 4 / 0 |

More lines did not help, and some wrong places then look certain. Why was not tested. The CAD lines were used as they are; a plan cleaned by hand, with only recesses and doors added, was not tried.

## Limits
- Six floors, one walk each, 40 sections; the parts above the held-out test are about two of them (14 sections). These are counts, not rates. As recorded: BE_2 only, registration only.
- The as-recorded sections were registered with two mapper threads up to e, c again and f with one.
- A first try with 300 images per section instead of the default 1100 was stopped after one section (195 of 298 images) and not used.

## Run
In a work folder with the dataset's files under `d/` (same paths), COLMAP 4.2.1:
```
COLMAP=<colmap> BRUSH=<script that runs brush_stub.py> python clips.py BE_2 walk
floorsplat run --until link BE_2_walk/p
python score.py BE_2 BE_2_walk/p reg          # then merge, link
python plan.py BE_2 <copy of the project>     # with the plan
python pairs.py E2_2 E2_2_walk/p
python repeat.py BE_2 BE_2_walk/p b,c,d,e 1,2,3
python floor.py BE_2 E2_2                    # size from the camera height
```
