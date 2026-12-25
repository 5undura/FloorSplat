# Why was a joined room 5% off in size?

In a rehearsal with two phone clips (ADVIO video 13: a corridor, then a room) each section was right by itself, but after link the room was about 5% off
in size against the corridor. This looks for the step that causes it.

## Result
- **Cause:** each section works out the phone's focal length by itself, and the two answers were 3% apart (1090 and 1057 px). The joined sections then do not
  fit exactly, and the bundle adjustment of link makes up for it by changing the size of one of them.
- **Fixed:** sections that look like one camera now get one common focal length before they are joined (`link.common_focal`, on by default).
- **ARKit cannot measure this.** Its own size changes at the very place where the clips meet. The trackers of the same walk are up to 13% apart here.
- **Not useful:** the camera height, the spread of the overlap and the vote's own uncertainty neither correct the size nor warn.

## What to measure against
Size of the room's units against the corridor's, by the trackers that filmed the same walk:

| Reference | Room units per corridor unit |
|---|---|
| ADVIO "ground truth" (inertial + points marked by hand) | 2.510 |
| ARKit | 2.419 |
| Tango (depth camera) | 2.220 |
| **Bridge**: a third clip over the joint, registered by itself (3 versions) | 2.315, 2.333, 2.355 |

- ADVIO's reference and ARKit differ by 5.9% (median) from one 20 s window to the next in video 13.
- The corridor and the room lie on the bridge to 0.5 to 1.1 cm (median). So the bridge is used below. Its three versions differ by 1.7%: **differences below
  2% mean nothing here.**

## Step by step, against the bridge
Size error of the second section. "Common" = both sections adjusted again with one focal length (1067 and 1064 px, the middle of what the sections of each
video found). Triangulation and bundle adjustment as in link, on the images and matches of [false_joins](../false_joins).

| Pair | Focal lengths | Vote | After bundle adjustment |
|---|---|---|---|
| 13 corridor and room, each its own | 1090 / 1057 | -3.3% | **-5.4%** |
| 13, common | 1067 / 1067 | -0.6% | -0.7% |
| 19 a and b, each its own | 1042 / 1101 | +2.6% | **+7.7%** |
| 19 a and b, common | 1064 / 1064 | +1.1% | +1.0% |

- Video 13 gave the idea; 19 was the test. In both, the bundle adjustment made it worse with two focal lengths and left it alone with one.
- With the other two bridges video 13 stays the same story: own -3.7 to -5.4%, common -0.7 to +1.1% after bundle adjustment.
- Which common value is taken hardly matters: with 1040, 1067 and 1090 px the vote was within 0.6% of the middle bridge.
- Reprojection error does not show the wrong focal length: 1.038, 1.035, 1.033 px at 1040, 1067, 1090.

**The whole link step**, from the sections as registered, started at the bridge's own answer:

| Pair | `common_focal` | Start found by link | After link | Camera distance from the bridge's answer, median / largest |
|---|---|---|---|---|
| 13 corridor and room | off | -3.3% | -5.9% | 0.17 / 0.58 m |
| 13 | on (1074 px) | -0.2% | -1.9% | 0.12 / 0.27 m |
| 19 a and b | off | +5.2% | +9.6% | 0.51 / 1.02 m |
| 19 a and b | on (1071 px) | +1.4% | +0.9% | 0.17 / 0.24 m |

One run each. The -5.9% is the "about 5%" of the rehearsal, whose own files are gone.

## Where the focal lengths agree
Size error against a precise reference, bundle adjustment as above. The flat's focal lengths are at most 0.9% apart, so the fix does nothing there. Here it was
forced on.

| Pair | Focal lengths apart | Each its own: vote, after | Common: vote, after |
|---|---|---|---|
| Flat 2600 and 6800 | 0.1% | -3.7%, -2.3% | -3.4%, -2.2% |
| Flat 5000 and 6800 | 0.2% | -1.4%, +0.1% | -0.5%, -0.1% |
| Flat 0 and 2600 | 0.3% | -0.3%, +1.6% | -0.6%, +1.4% |
| E2_2 b and f | 2.1% | +2.6%, +1.9% | +2.6%, +2.7% |

- **E2_2 gains nothing**, though the fix switches on there. Section b is itself 0.20 m off (median), so its size is not well defined. More matches agreed
  in the vote (68% to 85%).
- 31 right joins of the flat: size error of the vote 0.6% (median), 4.3% at most. That rest is not explained by the focal length.

## In placement too?
**No, not built in.** Placement votes before link, with each section's own focal length. Here both sections were adjusted with the common focal length first,
as in link, on the images placement picks (60, then 150). All 158 searches of [false_joins](../false_joins) with at least one section the rule applies to
(SlugTrails 110, ADVIO 48; in 148 it applies to both). The flat is left out: its focal lengths agree.

| | As now | Adjusted, own focal length | Adjusted, common focal length |
|---|---|---|---|
| Right joins | 8 | 8 | 8 |
| Right joins: matched points, median | 252 | 238 | 264 |
| Right joins: share that agrees, median (least) | 0.891 (0.744) | 0.877 (0.667) | 0.906 (0.755) |
| Joins at a wrong place | 1 | 0 | 1 |
| Wrong places with 10 or more points (29): share, median | 0.414 | 0.441 | 0.444 |
| Size off, 13 corridor and room (60 / 150 images) | -3.7 / -3.8% | -3.0 / -3.2% | **-0.5 / -0.6%** |
| Size off, 19 a and b (60 / 150 images) | +3.3 / +2.9% | +4.3 / +2.3% | **+0.6 / +1.3%** |

- **No right join gained or lost.** The 8 are 4 pairs, each searched twice. As now, the lowest share is 74%, far from the 60% limit.
- **Wrong joins: one gone, one new**, both with a section that is folded in itself. 13 a and f go already with their own focal length, so that is not the focal
  length. 19 a and c (39 points, 25 m off) is new: the second place that fitted equally well (39 of 39 points) no longer did (3 of 39).
- **The size gets better**, measured against the bridge. E2_2 b and f, with a precise reference: +0.1 / +2.2% now, +2.5 / +2.9% with the common one.
- **Time:** 4 s per section with 60 images (3 to 16), 11 s with 150 (5 to 41), two programs at a time.

**Link ends at the same result either way.** It votes again after its own adjustment, so it does not keep the start. Whole link, `common_focal` on, from both
starts:

| Pair | Start apart, size | After link's own vote | After link | Cameras apart at the end, median / largest |
|---|---|---|---|---|
| 13 corridor and room | 3.0% | 0.1% | 0.4% | 0.03 / 0.06 m |
| 19 a and b | 3.9% | 0.2% | 0.5% | 0.05 / 0.09 m |
| 19 a and e | 0.9% | 0.2% | 0.1% | 0.01 / 0.01 m |
| E2_2 b and f | 2.5% | 0.1% | under 0.1% | 0.002 / 0.002 m |

- Against the bridge at the end: 13 -1.4% (start as now) and -1.9%, 19 a and b +0.9% and +1.4%. All below the 2% that can be measured.
- With link turned off, or if it fails, placement's 3 to 4% stays in the result.

## What does not help

| Idea | Result |
|---|---|
| Size by camera height | flat: 3.6% off (median), up to 8.8%; the vote 0.6% |
| Uncertainty of the vote (leaving out blocks of images) | the real error was 0 to 42 times as large |
| Spread of the overlap | 33 right joins: rank correlation with the size error 0.15 |
| Votes, share of agreeing matches | -0.17, -0.34 |
| Rejecting a wrong focal length by reprojection error | see above: it does not show |

## How others do it
- Size drift is usually repaired by loops or by many overlaps (Strasdat, LSD-SLAM, Bourmaud and Megret). None of the sources corrects it from one short overlap.
- COLMAP advises one shared camera for all images of the same physical camera. Pure forward motion is a known case where focal length and movement cannot be
  told apart (critical motion sequences). A walk down a corridor is close to it.
- spirula-studio adjusts all its parts with one shared set of camera values before merging, for the same reason as here.

## Limits
- Two phone pairs, both with the same phone, and no exact reference for them: the bridge is made by the same program.
- "One camera" is guessed: same photo size within 5% and focal lengths within 4% of the middle one. Two phone models that close would be mixed up. Then set
  `link.common_focal: false`.
- Only link does this. Placing sections (`auto_place`, `seam_register`) still votes with each section's own focal length, so its start can be 3 to 4% off. Link
  repairs that, see "In placement too?".
- Splats trained per section keep the shape they had. Joint training uses the common focal length. No splats were trained here.
- CPU, one thread, COLMAP 4.2.1.

## Repeat
`FJ` = work folder of [false_joins](../false_joins), `COLMAP` = the program.
`getz.py` (trackers), `clips2.py` (bridge clips, then `floorsplat run`), `refocal.py` (one focal length), `bridge_focal.py`, `bridge.py`, `two_bridges.py` (size by the
bridge), `ba_size.py` (link's bundle adjustment), `link_bridge.py` (whole link).
In placement: `place_focal.py` (adjust and vote), `place_table.py`, `place_bridge.py`, `place_link.py`.
Ideas that did not help: `height.py`, `sigma.py`, `local.py`, `pred.py`, `focaldiff.py`. Trackers: `ref.py`, `four.py`, `sfm4.py`.

## Sources
- ADVIO: https://arxiv.org/abs/1807.09828, https://github.com/AaltoVision/ADVIO, data https://zenodo.org/record/1476931
- Strasdat et al., Scale Drift-Aware Large Scale Monocular SLAM: https://www.roboticsproceedings.org/rss06/p10.pdf
- LSD-SLAM: https://vnav.mit.edu/material/LSD-SLAM.pdf
- Bourmaud and Megret, Robust Large Scale Monocular Visual SLAM, CVPR 2015: https://openaccess.thecvf.com
- COLMAP, share intrinsics: https://colmap.github.io/faq.html#share-intrinsics
- Critical motion sequences, variable focal length: https://www.sciencedirect.com/science/article/abs/pii/S0262885602000124
- openMVS, hierarchical SfM: https://github.com/cdcseacave/openMVS/blob/develop/docs/design/HierarchicalSFM.md
- spirula-studio: https://github.com/harry7557558/spirula-studio/blob/master/src/sfm/map/Bottomup.h
