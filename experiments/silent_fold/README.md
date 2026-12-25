# A part of a section on the wrong place, with no warning (2026-12-25, CPU only)

**Result: images filmed right after each other tell. The new check (`colmap/seam.py`) warned about all 4 misplaced models of a corridor floor
it was not tuned on and about none of the 9 right ones. Repairing is another matter: mapping again with another seed put 1 of 5 such sections
right and never BE_2 b, the section this started with. So this is mostly a warning.**

## The problem
In `../slugtrails`, section b of BE_2 had every image registered, a small error and no warning, yet its last 9 seconds lay 17 m off. After a fast turn past
a bare wall the mapper had put the rest of the video on a corridor that only looks the same.

## The check
Matched images at most 8 apart in the video. The turn between two of them follows from their matches alone and is compared with the model. For every
place between two consecutive images:
- **wrong**: at least 60% of the matches across it contradict the model (turn off by 5+ degrees, and the matches fit the model 1.5 times worse than their own geometry)
- **loose**: fewer than 30 matches hold the two sides together. The model may be right, but only images from elsewhere say so

Videos only. No plan, reference or size needed.

## Measured
Off = at least 5% of the images more than 1 m or 10 degrees from the reference, after fitting the largest part that agrees. Models of 50 images or more.

| | Off: warned | Right: warned |
|---|---|---|
| **Used to choose the limits**: ADVIO (16 sections), SlugTrails E2_2 (5), BundleFusion apt0 (4), first registrations | 5 of 5 (4 wrong, 1 loose) | 0 of 20 |
| The same sections registered again, 12 runs | 5 of 5 (3 wrong, 2 loose) | 1 of 7 (loose) |
| **Held out**: SlugTrails BE_2, 6 sections, 13 models | 4 of 4 (3 wrong, 1 loose) | 0 of 9 |

- Of the 6 BE_2 models a user would get (the largest per section), b and d are off, both warned. b is a *loose* one: no match at all across the turn.
  The vertical-edge check (`../bent_section`) says nothing about b.
- Among the first ADVIO registrations are 13a and 17a, which the vertical-edge check misses.
- **Not seen**: one or two single images far off (E2_2 a: 2 of 497, 20 m), and parts that are shifted without being turned.
- d also got a *loose* warning at a place where the reference shows nothing wrong.
- Time: 1 to 9 s per section, 34 s for 1,100 images.

## Does mapping again help?
Same features and matches, other seed. Off = images off, before and after.

| Section | Before | Other seeds | Without the far pairs across the wrong place (not built in) |
|---|---|---|---|
| ADVIO 13a | 18 of 108 | **0, 0** | 0, 0 |
| ADVIO 17a | 9 of 108 | 8 of 95, 8 | 7, 3 |
| ADVIO 19b | 39 of 108 | 38, 39 | 30, 39 |
| ADVIO 13f | 47 of 108 | 32 | falls apart (largest piece 44) |
| BE_2 d | 51 of 279 | 47 of 279; 1 of 149 | 1, 1 of 149 |
| BE_2 b (*loose*) | 77 of 339, max 19.0 m | 77, 77, 77, max 19.0 m | - |

- `register` now also maps again when a place is **wrong** (`register.bend_retries`: up to 2 times without a plan, 0 with one). A retry is taken only
  if nothing looks wrong any more, it has at least 95% of the images and no larger reprojection error. By that rule 13a is repaired and the others keep
  their first model and the warning (13f was tried with one seed here; one of its two earlier registrations again had come out right). On BE_2 d the two retries took 6.4 minutes for nothing. Sections without the warning cost only the check.
- **loose** does not start a retry: three more seeds left b exactly as it was.
- **More frames at the turn**: 9 extra ones in b (every third left-out frame) did not repair it either: 80 of 347 images off. But now 72 matches spoke against
  the model, so it read *wrong* instead of *loose*. Leaving out the 400 far pairs across that place then gave the right answer in two pieces: 267 images, 0
  off (max 0.1 m), and 80 apart. It took 30 minutes on a busy CPU, once.
  So no advice to lower `extract.sharp_ratio`: 0.5 does keep 8 more frames in that turn, but registration with them was not run, and more frames alone were not enough.
- Leaving out the far pairs is promising but splits sections (13f, d, b) and failed on 19b. Not built in.

## Limits
- Two corridor buildings, one flat and short walks. The people recording SlugTrails stood still and turned often; those turns were cut out.
- One run per seed; registrations differ from run to run.
- Not tried with a floor plan or route, nor on photos (skipped: no video order).

## Repeat
Sections: `../corridor` (ADVIO), `../slugtrails` (`clips.py BE_2 walk`, then `floorsplat run --until register`), `../first_search` (apt0). Then
```
python check.py slug <clips>/b.json <BE_2 recording> <model folder> <db.db> [--remap <new folder> --seed 1 [--cut]]
```
The extra frames in b were added by hand. Data: [SlugTrails](https://arxiv.org/abs/2609.19876), [ADVIO](https://github.com/AaltoVision/ADVIO) (CC BY-NC 4.0),
[BundleFusion](https://graphics.stanford.edu/projects/bundlefusion/) (CC BY-NC-SA 4.0). Only measured with; nothing of them is here.
