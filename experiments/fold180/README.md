# Misplaced and bent parts seen from the empty space (2026-12-26, CPU only)

**Result: not built in.** The check (`blocked.py`) needs only the registered model: walls that one part of the video saw must not stand where another part looked right
through. It found 16 of 24 wrong registrations and warned about 2 of 46 right ones (both the same leftover piece of one room). But the two checks `diagnose` already
has see 15 of those 16, and the other one is a mapping that `register` did not keep, so no result a user gets would gain a warning. **A part folded by 180 degrees exactly onto a
twin corridor (SlugTrails BE_2 b), the reason for this search, is still not found: there everything agrees.**

## The check
For every image, the 3D points it did not match but that lie in its view. Its own points around that spot say how far it saw. A point is *in the way* if it
is nearer than 0.75 times all four of them, and *agrees* if it is within 12% of one. Then for every place between two consecutive images: points seen
only before it against the images after it, and the other way round. Warning: at one such place, at least 10 images have more points in the way than agreeing
ones, and those are at least 100 different points.

The idea is known for photo collections: [Heinly et al. 2014](http://vigir.ee.missouri.edu/~gdesouza/Research/Conference_CDs/ECCV_2014/papers/8692/86920780.pdf) split the
cameras and look for *conflicting observations*, structure of one half that the other half should have seen. Here the split is a moment in a video and the conflict is depth.

## Measured
Off = at least 5% of the images more than 1 m or 10 degrees from the reference (as in `../silent_fold`). Models of 50 images or more.

| | Off: warned | Right: warned |
|---|---|---|
| ADVIO and SlugTrails E2_2, models of `../silent_fold` (21 sections, 28 models) | 7 of 10 | 0 of 18 |
| SlugTrails BE_2, same (6 sections, 16 models) | 4 of 6 | 0 of 10 |
| ADVIO 13e, 16b, 16c, 17e, 19e with twice the frames, all pieces (26 models) | 5 of 8 | 2 of 18 |
| BundleFusion apt0, furnished flat (10 sections by themselves, then 38 more runs of the same rooms) | - | 0 of 48 |

- **The limits were set after looking at the first three rows**, so only the flat is a held-out test, and it has no wrong model. The first rows were at
  first tried with a share of images instead; the limits of 10 images and 100 points were then fixed once and not changed.
- Mapped again afterwards with a new seed, so really unseen: 13a, 13f (65 images) and 19b came out right and got no warning; 17a (8 of 108 off, 13.2 m) was missed
  again (`seam.py` names it).
- **What it adds**: four of the found ones, all in the third row, had no *wrong* and no *loose* place in `seam.py`. Three of them are bends that the vertical edges
  (`bend.py`) show too: 13e twice (20 degrees) and 17e (29). **Only 16b is new**: 221 images drift away by up to 5.0 m without turning. It was a retry that
  `register` did not keep, so no model a user would have got gains a warning here. Nothing new in the first two rows.
- **Missed**: BE_2 b and its copy with extra frames; 19c twice, 16b and 16c (parts that never see each other's space); 17a (9 images); one piece of 16c (84 points).
  Of these, `seam.py` names BE_2 b, 19c, 17a and the 16c ones; one mapping of 16b (56 of 221 off, 7.7 m) has no warning from either.
- **False alarms**: two mappings of the same small piece of 13e, 123 and 130 images, right to 0.3 m, 150 and 244 points. A user would not get that piece (the largest is used). The reason was not looked into.
  Close to it: 13f mapped right had 260 points but only 9 images. The others stay at 34 points or fewer.
- Time: 1 to 3 s for 100 to 300 images, 9 to 20 s for 1,100, on a busy CPU.

## Broken on purpose
As with a fast turn: 25 right sections, broken at 30, 50 and 70% of the video, every match across the break removed (`made.py`; only in the last row they stay). Warned:

| After the break | ADVIO (11) | E2_2 (5) | BE_2 (4) | flat (5) |
|---|---|---|---|---|
| nothing moved | 0 of 33 | 0 of 15 | 0 of 12 | 0 of 15 |
| turned by 180 degrees on the spot | 6 of 33 | 9 of 15 | 6 of 12 | 9 of 15 |
| turned by 90 degrees | 2 of 33 | 4 of 15 | 0 of 12 | 9 of 15 |
| moved back by 3 m | 12 of 33 | 10 of 15 | 5 of 12 | 6 of 15 |
| bent evenly by 25 degrees | 12 of 33 | 2 of 15 | 4 of 12 | 2 of 15 |

So no warning does not mean the section is right: a part swung into space nobody looked at blocks nothing. A real mapper puts it where it finds matches, which is
more often on top of something. At such a break `seam.py` can only say *loose*, right or wrong; this check then tells some wrong ones apart.

## Tried, not used: do images in the same place match?
Images at least 20 apart in the video that the model puts within 1 m and 20 degrees should match when asked (`same_place.py`, up to 250 pairs, 15 or more verified matches).

| Section | Match | Matches as a share of the image's own 3D points (median) |
|---|---|---|
| BE_2 b, folded | 83% (70% between the right and the wrong part) | 0.13 |
| 6 right ones (BE_2 a, f; E2_2 a, b, h; ADVIO 19e) | 98 to 100% | 0.17 to 0.62 |
| BE_2 c, right | **40%** (43% with another draw of pairs) | 0.00 |

A right section reads worse than the folded one, and in 7 of the 16 models asked (among them 13a and 19b, both off) no two images fit the question. One fold is not enough to
set a limit between 0.13 and 0.17. For BE_2 b the *nothing holds the section together* warning remains the only sign.

## Limits
- One mall, two corridor buildings, one flat. Runs of one section are not independent.
- 180 degree folds: one real case, not found.
- Things that move while filming (doors, people who stand for long) could give a false alarm; not tested.
- Not tried: the walked path crossing walls (the check uses all that was seen, not only where the camera went), and two layers of floor.

## Repeat
Models as in `../silent_fold`, `../corridor`, `../slugtrails` and `../first_search`; then `python score.py advio <clip>.mp4.txt <model>` (add `--break` for the second table).
`python same_place.py <model> <db.db> <new folder>` needs COLMAP.
Data: [SlugTrails](https://arxiv.org/abs/2609.19876), [ADVIO](https://github.com/AaltoVision/ADVIO) (CC BY-NC 4.0), [BundleFusion](https://graphics.stanford.edu/projects/bundlefusion/)
(CC BY-NC-SA 4.0). Only measured with; nothing of them is here. Related: [Zach et al. 2010](https://people.inf.ethz.ch/marc.pollefeys/pubs/ZachCVPR10.pdf) and [Jiang et al. 2012](https://www.ece.nus.edu.sg/stfpage/eleclf/cvpr12_sfm.pdf) (missing
correspondences), [Yan et al. 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Yan_Distinguishing_the_Indistinguishable_CVPR_2017_paper.pdf).
