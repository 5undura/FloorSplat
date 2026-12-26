# The part of a video that registration leaves out (2026-12-25, CPU only)

**Result: it can mostly be brought back without filming again and without a floor plan. In 7 of 11 split sections
20 to 255 missing images came back, all within 0.81 m of the reference. The four others were left as they were: in one the rest would have
landed on the wrong place, in three the largest model was wrong itself. It is on by default (`register.gather_parts`).**

## The problem
In a run on phone clips, a room (ADVIO 13e, 24 s) kept only 260 of 370 images; the end was missing. COLMAP had not lost it: it had made
several models of the video and register uses the largest. This is common: 11 of the sections registered for these experiments had 10 or more
images outside the largest model.

## Why a video splits
Nearly always a fast turn or something close to the camera. `extract` drops the blurred frames there, so the next kept one can be half a second
later. In 13e the models shared 20 images, but not one match joined the remaining ones near the break. What helps differs:

| Section | Largest model | COLMAP goes on with lower limits | More frames at the breaks | Both |
|---|---|---|---|---|
| E2_2 d (221 images) | 132 | 177 | 132 | **221** |
| E2_2 h (272) | 104 | 104 | 112 | **124** |
| BE_2 a (564) | 432 | 564 | 432 | **564** |
| BE_2 f (584) | 329 | 329 | not run | **584** |
| BE_2 c (470) | 183 | 184 | not run | **295** |
| BE_2 e (362) | 169 | 275, **105 of them off by up to 12.8 m** | not run | 276, **105 off by up to 14.2 m** |
| BE_2 d (355), wrong itself | 279 | 349, 120 off | not run | 350, 121 off |

Limits = fewer matches needed to add an image (15 instead of 30, 15% instead of 25%). More frames = every second one of those left out within 3 kept
images of the break. So both are needed, and the result has to be checked: e lands on the wrong place.

## What register does now (`colmap/gather.py`)
1. Another model that shares 6 or more images with the largest one, 80% of which lie on each other, is laid on it (without the shared ones that do not).
2. Where a model still ends, left-out frames are added in a copy of the database and COLMAP goes on from the model with the lower limits (up to 3 times).
3. The result is used only if the images filmed right after each other agree with it (`../silent_fold`), the vertical edges do not call it bent
   (`../bent_section`) and it has at least 10 images more. The model to be added has to pass as well. A single image that jumps away and back is left out.
4. The added frames are taken out again: they are blurred, training should not see them. The mapper's own models stay in `sparse_parts_<time>`.

Nothing is done with a floor plan or route (register has other steps there), for photos, or when the largest model is wrong or bent itself.

## Measured
Errors against ARKit (ADVIO) or the SlugTrails reference, after fitting the largest part that agrees. Off = over 1 m or 10 degrees.

| Section | Images before | After | Error before: median / max | Brought back: median / max | Off, before / after | Time added |
|---|---|---|---|---|---|---|
| ADVIO 13e | 260 of 370 | **363** | 0.12 / 0.46 m | 0.51 / 0.81 m | 0 / 0 | 50 to 133 s |
| ADVIO 17e | 241 of 404 | **390** | 0.07 / 9.21 m | 0.40 / 0.75 m | 1 / 1 | 538 s |
| BE_2 a | 432 of 564 | **563** | 0.10 / 0.18 m | 0.09 / 0.12 m | 0 / 0 | 153 s |
| BE_2 c | 183 of 470 | **339** | 0.05 / 0.10 m | 0.07 / 0.12 m | 0 / 0 | 196 to 318 s |
| BE_2 f | 329 of 584 | **584** | 0.06 / 0.11 m | 0.14 / 0.26 m | 0 / 0 | 225 s |
| E2_2 d | 132 of 221 | **220** | 0.05 / 0.18 m | 0.07 / 0.36 m | 0 / 0 | 93 to 315 s |
| E2_2 h | 104 of 272 | **124** | 0.02 / 0.06 m | 0.04 / 0.09 m | 0 / 0 | 267 s |
| BE_2 e | 169 of 362 | 169 | 0.02 m (median) | refused, rightly: 105 of 276 off | 0 / 0 | 106 s |
| ADVIO 16c, an earlier model | 112 of 228 | 112 | 0.10 / 0.40 m | refused, rightly: 159 of 174 off | 0 / 0 | 267 s |
| BE_2 d, ADVIO 16b, 16c | 279 of 355, 237 of 308, 172 of 228 | same | | not tried: the largest model is wrong itself | | 7 to 9 s |

- 13e, 17e, E2_2 d and BE_2 c were run again with the finished code, 17e through `register` and `diagnose` themselves: same images. The others were
  run before the bend check and the 10 image limit were added; their models pass both.
- The images that were there stay where they were, except in BE_2 f: median 0.06 -> 0.15 m.
- The parts of 13e and 17e are right in themselves (13e: 0.05 m) but hang on by a few images, so they sit slightly turned and the error grows to the end.
- E2_2 h could have had 239 images, 0 off (max 0.4 m). The check refused them because no match held one place together.
- Five more ADVIO clips (13b, 18a, 18d, 19d, 19e) came out whole; nothing is done there, and it costs nothing.

### Other mapping attempts of the same sections
Register maps a bent section several times. The attempts it did not use are further split models, mostly worse ones:

| Attempt | Before | Result |
|---|---|---|
| 13e, third | 159 | **367 (370 before single stray images are left out), 0 off**, brought back 0.16 / 0.38 m |
| 16c, second and third | 112, 112 | refused twice, wrongly: 228 of 228 images, 0 off (max 1.0 and 0.9 m) |
| BE_2 d, second | 149 | refused, rightly: 70 of 350 off |
| 16b, third | 221, 56 of them off unnoticed | first used for 5 images more, with 210 off. Now left alone (under 10 images gained) |

The first and fourth row changed the method. In 13e the second model was bent by 20 degrees and still agreed on 18 of the 20 shared images: laid on the largest
one it put 134 images up to 6.7 m off. Since then every model is checked for bends before it is added. Without it, the frames in between brought all
back.

## Held-out test (this part was written before anything was measured, 2026-12-26)
The limits were chosen on the sections above. Here they are tried on floors that played no part in it.
- **Data**: the SlugTrails floors registered for the held-out test of [false_joins](../false_joins), with the code from before `gather_parts`: PS_2 (a building not used
  before), BE_0, E2_3, BE_1. One section per corridor, cut on the walked path alone. Floors not registered in time are named as open.
- **Which sections**: every finished one with 10 or more extracted images outside the largest model. All of them, whatever comes out.
- **How**: `bring_back.py` on the models register ended with. Models that its bend retries left behind (`sparse_fold*`) are tried too if they are split in the same way, but
  listed apart: the same video, so not independent.
- **Errors** as above, against the SlugTrails reference. Off = over 1 m or 10 degrees. A section got worse if more images are off than before. A refusal was right if the refused model has
  more images off than before, wrong if not.
- **Fixed whatever comes out**: every limit in `gather.py`. If something fails it is described, not tuned on these sections.

### Result of the held-out test
All four floors, 26 sections; 15 had 10 or more images outside the largest model. **7 got images back (627 images): 602 are within 1 m and 10 degrees, 25 are off, all in BE_1 c.** 1 was left alone and 2 were refused
rightly, 2 refused wrongly (41 right images lost), 3 gained nothing or too little. With the fix below, no image that was right before is off afterwards.

| Section | Images before | After | Error before: median / max | Brought back: median / max | Off, before / after | Time added |
|---|---|---|---|---|---|---|
| PS_2 e, method as planned | 201 of 268 | **268** | 0.05 / 0.08 m | 0.07 / 0.09 m | 0 / **1** | 98 s |
| PS_2 e, after the fix below | 201 of 268 | **268** | 0.05 / 0.08 m | 0.05 / 0.08 m | 0 / 0 | 67 s |
| PS_2 f, with the fix, unseen | 267 of 422 | **422** | 0.05 / 0.13 m | 0.04 / 0.10 m | 0 / 0 | 138 s |
| BE_0 b, with the fix, unseen | 237 of 408 | **338** | 0.03 / 0.06 m | 0.38 / **0.92 m** | 0 / 0 | 268 s |
| BE_0 d, with the fix, unseen | 180 of 246 | **246** | 0.05 / 0.10 m | 0.06 / 0.12 m | 0 / 0 | 78 s |
| E2_3 e, with the fix, unseen | 337 of 429 | **416** | 0.08 / 0.13 m | 0.04 / 0.11 m | 0 / 0 | 352 s |
| BE_1 c, with the fix, unseen | 305 of 407 | **387** | 0.06 / 0.16 m | 0.72 / 1.19 m | 0 / **25** | 161 s |
| BE_1 d | 404 of 455 | same | 0.07 / 0.22 m | refused, rightly: 32 of 51 off | 0 / 0 | 243 s |
| E2_3 g | 153 of 321 | same | 0.02 / 0.14 m | refused, rightly: 44 of 121 off | 0 / 0 | 359 s |
| E2_3 d | 598 of 670 | same | 0.15 / 0.31 m | refused, wrongly: 31 images, 0 off (0.23 m) | 0 / 0 | 256 s |
| E2_3 f | 388 of 398 | same | 0.08 / 0.18 m | refused, wrongly: 10 images, 0 off (0.13 m) | 0 / 0 | 195 s |
| E2_3 c | 129 of 219 | same | 0.02 / 0.04 m | only 8 images more, left | 0 / 0 | 4,578 s, now 429 s |
| BE_1 g, with the fix, unseen | 175 of 386 | **252** | 0.09 / 0.28 m | 0.60 / 0.92 m | 0 / 0 | 187 s |
| BE_1 h | 186 of 408 | same | 0.05 / 0.46 m | only 2 images more, left | 0 / 0 | 186 s |
| BE_1 e | 401 of 423 | same | 0.05 / 0.11 m | nothing gained | 0 / 0 | 55 s |
| PS_2 d | 221 of 371 | same | 0.07 / 3.04 m | not tried, rightly: 32 images are off already, and it was noticed | 32 / 32 | 5 s |

PS_2 a, b and c, BE_0 a, c and e, E2_3 a and b and BE_1 a, b and f came out whole or miss fewer than 10 images. In BE_0 b 70 images are still missing. The two other mappings of PS_2 d are the same as d (32 and 36 off, not tried). Two
other mappings of BE_1 e have 105 of 401 images off, noticed and not tried.

**What is brought back can have the wrong size.** BE_1 c is worse than before by the rule above: 25 images 1.0 to 1.2 m off. The part is right in itself (0.09 m at most) and
turned by only 2 degrees, but too small against the rest, so the error grows along its 11 m. See the next part. Not solved, but `diagnose` now says so.

**A second fault showed up and is fixed.** The first image of PS_2 e was right before (0.04 m) and stood 7.7 m off afterwards. The smaller model had it too, 7.8 m off on 7 points: the one of the 13
shared images that did not agree. `model_merger` took its place from there. Now shared images that do not lie on each other are left out of the smaller model before the two
are merged. No limit was changed for it. The count of agreeing images was also corrected: when no good fit was found it counted images that only pointed the same way (16c, third attempt:
17 of 17 where 2 fit). The sections in the table above keep their counts. **From here on the floors are run with the fix**, so PS_2 e is no longer unseen for it.

**A third one, only time, is fixed.** E2_3 c took 76 minutes. COLMAP's mapper writes only the model it was told to go on from, but afterwards it started others from the images left,
and with the lower limits that can take very long. It is now told not to (`--Mapper.multiple_models 0`): 429 s. E2_3 c and BE_1 c run again came out with the same images and the same errors.

## Why the size can be wrong (these floors had been seen by then)
Size of the parts of 1 m or more against the rest, by the reference: BE_0 b -18.3%, BE_1 g +13.7%, BE_1 c -9.6%; the other seven +0.5 to +2.9% and -1.0 to -2.6% (BE_0 d, E2_3 e, BE_2 a, c, f, E2_2 d twice).

- **Not the focal length** (that was it in `../link_size`): the models of 60 or more images agree within about 1%, before and after.
- **The size slips while turning nearly on the spot**, over 20 to 40 frames, not at one cut. BE_0 b: about 150 degrees within some 0.7 m. In BE_1 c 30 to 80 points are seen on both sides
  there. In BE_1 g about half of the error is already inside the largest model, in a turn long before the join.

No signal the program has tells the wrong ones apart:

| Signal | Wrong size: BE_0 b, BE_1 c, BE_1 g | Right size |
|---|---|---|
| Uncertainty of the size from the points seen on both sides, worst place at the join | 1.43, 0.86, **0.14%** | BE_0 d 0.31%, E2_3 e 0.05%, BE_2 a **2.94%** (0.8% off) |
| Fewest points seen on both sides | 109, 29, 281 | BE_0 d 83, E2_3 e 218, BE_2 a 31 |
| Camera height above the floor, part against rest | -14, -18, +1% | E2_2 d **+14%** (0.4% off), others with a clear floor +3 to +4% |
| Walking speed, part against rest | -48, -8, -4% | up to -50 and +37%: people do walk faster and slower |

The four others that came back right were not put to the first two tests with their added frames: BE_2 a and BE_1 g already rule out any limit.
So nothing is refused. `register.json` names the stretches brought back (`gather.runs`), and `diagnose` warns that their size may be off, with the seconds.

## Limits
- 9 sections of two corridor buildings and one home, limits chosen on the same ones. The held-out test has three corridor buildings (two of them known, other floors) and no home.
- A wrong part is only noticed at the places where it was joined, or if it is bent. A model that is wrong without being noticed stays wrong (16b, third attempt).
- The place of the part can rest on the shared images alone. `diagnose` then says "nothing holds the section together at ..."; look at it in a viewer.
- Phone clips at 0.9 megapixels, CPU, one COLMAP thread; the machine was running other work, so times are upper bounds. COLMAP results differ from run to run.
- Not tried on a GPU or with 4K clips.

## Again
`join_size.py` measures the size of the parts and how firmly the join holds it. `breaks.py` counts the matches between the models of a section, `bring_back.py` runs `gather` on a finished one and compares with the reference. Clips and
references as in `../corridor` and `../slugtrails`.
