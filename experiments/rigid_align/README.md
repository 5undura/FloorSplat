# Placing a room that touches a video only in its middle (2026-12-23, CPU only)

**Result: on a real flat, the first image search (60 images, mostly from both ends of the videos) placed 1 of 6 sections.
150 images spread evenly, with each section kept as one rigid piece, placed all of them, and refused four mirrored rooms
that have no right place.** Not yet run on the validation building (room3 and room6 of `paper_e1`).

## Data
BundleFusion `apt0` (https://graphics.stanford.edu/projects/bundlefusion/, CC BY-NC-SA 4.0, not part of this repository):
one walk of 89 m through a flat, 8,560 frames of 640x480. The sensor poses are too rough to be the reference (bundle
adjustment moved section A by 20 cm), so every 4th frame (2,140 images) was registered with COLMAP 4.2.1 (all registered, 0.77
px) and scaled to the sensor poses.

A trial = section A (4,400 frames, 1,100 images) and section B (1,120 frames, 280 images) filmed at another time. The rule
in `choose_trials.py`, not a person, picks them: both see the same place only in the middle 70% of A.

## 1. Same images, same matches, two ways to align
A and B are cut from one registration here, which flatters the errors, most of all those of the rigid way.
Error = median camera distance to the reference.

| A, B (first frame) | ends, 60 images: one by one | even, 60: one by one / rigid | even, 150: one by one / rigid |
|---|---|---|---|
| 1200, 0 | not placed | 10.4 cm / 0.3 cm | 1.4 cm / 0.1 cm |
| 3200, 1000 | not placed | 7.3 cm / 0.4 cm | 14.0 cm / 0.1 cm |
| 3400, 1200 | not placed | 3.8 cm / 0.3 cm | **not placed** / 0.1 cm |
| 3400, 1600 | not placed | 1.5 cm / 0.2 cm | 17.9 cm / 0.1 cm |
| 3400, 2000 | 7.7 cm | 7.4 cm / 0.1 cm | 1.4 cm / 0.0 cm |
| 3800, 2400 | not placed | 4.3 cm / 0.2 cm | 1.3 cm / 0.1 cm |

- **One by one** (image_registrator, the way until now): in 3400, 1200 with 150 images, 125 to 137 of 150 images attached
  but all were off by about 0.5 m and 11 degrees. The first image attached a little wrong and the others followed it.
- **Rigid** (`colmap/rigid_align.py`): both sections get their own 3D points, then all matches vote for one similarity.
- With 60 images from the ends, the rigid way passes its limits (30 points, 6 images) only in 3400, 2000.

## 2. The whole step, A and B registered separately
As in a real project. Rigid way, new limits.

| A, B | Images | Agreeing points | Share of matches | Error (median, max) | Placed |
|---|---|---|---|---|---|
| 1200, 0 | even 150 | 714 | 95% | 0.9 cm, 2.2 cm | yes |
| 3200, 1000 | even 150 | 722 | 89% | 1.3 cm, 1.9 cm | yes |
| 3800, 2600 | even 150 | 1,155 | 93% | 0.7 cm, 1.1 cm | yes |
| 3800, 2600 | even 60 | 107 | 96% | 0.7 cm, 1.1 cm | yes |
| 1200, 0 / 3200, 1000 / 3800, 2600 | ends 60 | 14 / 11 / 5 | 80% / 69% / 71% | - | no |
| 3800, 2600 **mirrored** | even 150 | 39 | 32% | no right place | no |
| 3200, 1000 / 1200, 0 / 3800, 1000 **mirrored** | even 150 | 7 / 7 / 3 | 14% / 50% / 6% | no right place | no |

A mirrored room looks real but fits nowhere, so placing it is always wrong. One of them reached 39 agreeing points, above
the limit of 30 (the spread check still refused it). That is why at least half of all matches must agree now.

## 3. The first alignment of the link stage
`trial_link.py`: steps 1 to 4 of link. The start placement of B is 0.5 m, 8 degrees and 10% in size off. Both ways use the
same matches between images near the contact. Time = triangulation and registration on 2 CPU threads, two runs at once.

| A, B | One by one | Rigid first |
|---|---|---|
| 1200, 0 | 3.8 cm, 304 s (second try, broad pairs) | 1.2 cm, 36 s |
| 0, 5000 | **refused twice, stayed 51 cm off**, 378 s | 0.7 cm, 48 s |
| 3200, 1000 | 1.0 cm, 122 s | 0.8 cm, 30 s (alone on the machine) |
| 3800, 2600 | 2.3 cm, 130 s | 2 images matched, too few: one by one ran, same result, 134 s |
| 1800, 6800 | refused | refused |

- The first run of 3200, 1000 refused a right answer (437 points, 0.9 cm) because the points spread over 0.45 m, under
  link's limit of 0.5 m for cameras. The limit for matched points is now 0.25 m, as in merge; the table has the new run.
  The limit was set on these same trials, so they do not test it.
- 1800, 6800 was refused for a good reason: 595 points agreed on one place and 373 on another, and using the first would
  have been 40 cm off. The rooms do not look alike here. Section 6800 itself is bent: registered alone, its cameras are 39 cm
  (median) and up to 1 m off. Two places with many points can therefore mean a bent section, and the message says so now.

## 4. Why section 6800 was bent
All sections here were registered with COLMAP's `global_mapper` to save time. FloorSplat's own default is the incremental
mapper (`register.pass2_mapper: incremental`).

| Section 6800 (280 images, same matches) | Camera error (median, max) | Placed on 1800 (even, 150 images) |
|---|---|---|
| global_mapper | 39 cm, 100 cm | link refused it (part 3) |
| incremental mapper, 390 s on 2 threads | 1.0 cm, 3.4 cm | yes, 1.1 cm (max 2.4 cm), 2,287 points, 94% of matches |

- The bend is at one turn (frames 7184 to 7220): both halves are right by themselves, but 33 degrees and a third in size apart.
  This is one more case for keeping the incremental default; the setting already warns that global folds.
- **Not solved: seeing the bend from the section alone.** Comparing the model's rotation with the matches of neighbouring
  images gives at most 0.55 degrees in the bent section and up to 0.83 in good ones. The number of points that cross the
  turn (208) is not special either (191 at another place that is right). Only the second section revealed it.
- Only the incremental runs of 6800 and 5000 were made (5000: 2.1 cm median, against 0.6 cm with global_mapper).

## Limits
One furnished flat with a lot of texture, one camera, one walk. White corridors and rooms that really look alike have
far fewer good matches; the share limit of 50% may be too strict there. Few pairs: three in part 2 and five in part 3, four mirrored.

## Repeat
Needs a COLMAP 4.2 (`COLMAP=<path>`, CPU is enough), `FLAT_WORK=<folder>` with `x/apt0/` = the unpacked `apt0.zip`.
1. `choose_trials.py`
2. Register every 4th colour frame, named `sfm/img/<6 digits>.jpg`, into `sfm/db.db` and a model (feature_extractor with one
   OPENCV camera started at 582.871 px, matches_importer with the next 16 frames and covisible pairs, global_mapper).
3. `undistort_flat.py <model>`, then `register_section.py 1200:5600 0:1120 ...`
4. `trial.py 1200 0 even-150` (add `mir` for the mirrored room), 4 to 6 minutes each on 2 threads; `trial_link.py 1200 0`
