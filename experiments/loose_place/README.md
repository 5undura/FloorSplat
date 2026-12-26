# A place in a section that nothing holds together (2026-12-26, CPU only)

**Result: not built in; the warning stays as it is.** Most such places are right (13 of 16). Of the 3 wrong ones, adding the left-out frames and mapping on from the larger part put one
nearly right (SlugTrails BE_0 e: the second part 31 m and 90 degrees off, afterwards 1.5 m and 0.4 degrees), made one better but still wrong, and left the known 180 degree case as it was.
A run that stopped early on purpose: not all right places were tried, so whether it is harmless is not shown.

## Plan (written before anything was measured, 2026-12-26)
`diagnose` warns "nothing holds the section together at ..." where fewer than 30 matches of images filmed right after each other agree with the model
(`colmap/seam.py`, *loose*). Nothing is done about it. A new case started this: SlugTrails BE_0 e, 500 images in one model, both parts right in themselves
and wrong to each other from image 237 on. That case was known before this plan.

1. **How often is a loose place right?** Every finished registration still on disk with a reference (SlugTrails BE_0, BE_1, BE_2, E2_2, E2_3; largest model of each, retries and
   earlier mappings listed apart), plus the numbers already in `../silent_fold`. A place is *wrong* if the parts on its two sides, each fitted to the reference by itself, are more than 1 m
   or 10 degrees apart (the smaller part moved by the fit of the larger one, median of its images); if a side is too short to fit (under 10 images) the images off are counted instead.
2. **Can it be tied from the video?** At every loose place, right or wrong: the frames `extract` left out around it are added and matched with their neighbours as `colmap/gather.py` does.
   First only: is there now a chain of verified matches from one side to the other? If so, the model is cut there, the larger part kept, and COLMAP goes on from it (`gather.py`, limits
   unchanged). It counts as repaired if fewer images are off, as harmed if more are.
3. **If it cannot be tied**: leave it (as now), or use the larger part only and name the missing seconds. Counted: wrong images avoided, right images lost.

Built in only if it repairs something and harms no section measured. `gather.py`'s limits stay as they are.

## Measured
### 1. How often is a loose place right?
SlugTrails, model used of each section. Metres and degrees = how far the smaller side is off (median) once the larger one is fitted to the reference.

| Place | Images on the two sides | Off | |
|---|---|---|---|
| BE_0 e | 263 + 237 | 31.4 m, 90 degrees | **wrong** |
| E2_3 b | 367 + 144 | 27.8 m, 0 degrees | **wrong** (its larger side has misplaced images itself) |
| BE_2 b | 262 + 77 | 16.9 m, 179 degrees | **wrong** |
| 13 places in 9 sections (E2_3 c, d, e (4), g (2); BE_2 a, c, d; E2_2 d, h) | 5 to 162 on the smaller side | 0.01 to 0.45 m, up to 5.3 degrees | right |

- `seam.py` counted 0 matches for and 0 against at all three wrong ones, but also at 9 of the 13 right ones, so its numbers do not tell them apart.
- 17 more sections (of 29: BE_0, BE_1, BE_2, E2_2, E2_3) had no loose place.
- BE_2 a, c and E2_2 d, h are models that `gather_parts` had enlarged: there matches with the added frames do hold the place, and `diagnose` knows that.
- Other mappings of the same sections: 2 wrong (E2_3 b again; a piece of 22 images of E2_3 c), 2 right (BE_2 d twice).

### 2. Can it be tied from the video?
Before = BE_0 e, E2_3 b, BE_2 b as registered. Chain = matches at the weakest link of the best chain across the place, images at most 20 apart. Off = over 1 m or 10 degrees.

| Section | Frames added | Chain before / after | Images off before | Images off after | Second part against the first, before / after |
|---|---|---|---|---|---|
| BE_0 e | 19 | 0 / **85** | 238 of 500 | 87 of 500 (max 42.6 -> 2.8 m) | 31.4 m, 90 degrees / **1.5 m, 0.4 degrees** |
| E2_3 b | 7 | 88 / 66 | 511 of 511 | 100 of 512, max 26.5 m | 27.8 m / 3.0 m |
| BE_2 b | 19 | 0 / 27 | 77 of 339 | 77 of 339, max 19.0 m | no change |

- **A chain exists in all three**, so a chain alone says nothing about the outcome. In BE_2 b the mapper still prefers the twin corridor; now the place reads *wrong* (234 matches against) instead of *loose*,
  as in `../silent_fold`.
- **BE_0 e**: both parts right in themselves (0.11 and 0.04 m) and now joined by real matches, 133 s. The rest of 1.5 m is just over the limit of the plan, so by that rule it is not fully repaired.
- **E2_3 b**: afterwards short runs and single images stand 6.6 and 26.5 m along the corridor, turned right, between images that are right. The only warning left is the same loose place.
- **Right places tried**: E2_2 h, BE_2 a and c, nothing off before or after. But BE_2 c kept 295 of 339 images (E2_2 h went from 124 to 150, BE_2 a from 563 to 564).
- **Not run**: BE_2 d, E2_2 d, E2_3 c, d, e and g.

### 3. Using only the larger part?
No. It would take out 458 images on the wrong side of the three wrong places, and at least 680 right ones in the other sections (E2_3 e, with four places, not counted).

## Limits
- One data set, floors of two buildings; 3 wrong places. One run each, on a busy CPU.
- Two of the three wrong places are in the floors registered for `../false_joins`; registrations differ from run to run.

## Repeat
`places.py` (question 1) and `tie.py ... --map` (question 2), usage in the files. Data: [SlugTrails](https://arxiv.org/abs/2609.19876), only measured with.
