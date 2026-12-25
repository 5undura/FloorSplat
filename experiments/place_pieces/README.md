# Sections that touch each other but not the first one (2026-12-25, CPU only)

**Result: without a floor plan, sections left over are now tried among themselves. On SlugTrails E2_2 b and f come out of the whole flow joined, 0.13 m and 0.9
degrees off (before: both alone beside the others), and none of the other sections was joined wrongly. In a flat with a first section that touches nothing, the other three were
joined within 2.7 cm. The price is more searches: 46 minutes more for four sections left over, on a busy CPU.**

## What changed
- `auto_place.place`: when nothing more attaches to the first section's group, the first section left over starts a group of its own and the rest are tried
  against it: same searches, same limits. Repeated until none is left. No pair is searched twice.
- Such a group is put beside the others as one piece. The warning names its members; `merged/layout.json` has them in `beside_group`. Merge, link, qa and
  moving by hand keep it together; with a floor plan it is placed on the plan as a group of its own.
- Each section's image features are kept until placement is done, instead of extracted again for every pair.
- link stopped on this data because only one image of h matched the placed sections, and COLMAP's triangulation needs two. Fixed; it is older than this change.

## SlugTrails E2_2 (walk arm, `../slugtrails`)
**Not a held-out test for this change**: the gap was found here. Sections a, b, d, f, h only, registered again; d and h got just 60% and 38% of their images in
this run. Default settings, no floor plan, no trained splats (`../slugtrails/brush_stub.py`).

| Section | Placement | Error after merge | Error after link |
|---|---|---|---|
| a | sets the frame | | |
| b | beside, starts the piece b + f | | |
| f | joined to b by the first search | 0.13 m, 0.9 degrees, size x1.02 | 0.14 m, 0.6 degrees, size x1.00 |
| d, h | beside, alone, with a warning | | |

- Error = median of f's cameras against b, by the dataset's reference path. Differences this small are within what that path can show.
- link used the two places where b and f touch and kept them together. a, d and h kept their place, with a warning each.

## BundleFusion apt0
Four sections registered separately (`flat.py`). The first is a mirrored copy of one of them, so it can touch none. Layout search off.

| Section | Placement | Error, median / max |
|---|---|---|
| mirrored copy | sets the frame | |
| a | beside, starts the piece a + b + c | |
| b | joined to a | 1.1 / 2.7 cm |
| c | joined to b | 1.0 / 1.6 cm |

Both searches refused a, b and c against the mirrored copy. One came close: a, second search, 15% of the matches agreed.

## Time
Other jobs ran on the same 4 cores, so these are rough, one run each.

| | Against the first section | Among themselves |
|---|---|---|
| E2_2, 4 left over, 10 searches among themselves | about 60 min | 46 min |
| apt0, 3 left over, 2 searches | 68 min | 7 min |

- Quick when they join in the first search. Slow when nothing fits: then every pair costs a first search, one with 150 images and up to 10 tries from the layout.
- E2_2's first searches ran before features were kept, everything after that with it. The pair b and f alone: 322 s without, 130 s with both sections'
  features there already. All three runs joined them; votes 363 to 377, size within 2% (two runs on the very same features differ that much too).

## The wrong section of BE_2, c: would a loop have caught it?
From the recorded results and the code, not run again. c joined b (18.8 m off, 52% of the matches agreed). The second search tries every placed section and refuses when
two accepted placements disagree, but c was accepted against b only. With a to b and b to c there are two links among three sections and no loop, so no
rule that exists can notice it. A rule that uses the missing link between a and c would be new, and is not built.

## Limits
- Two scenes; one pair of sections in the corridor data. Whether two sections that only look alike get joined more often now is not measured: more pairs
  are tried, each with the same chance of a mistake.
- Pieces of three or more in the whole flow, and pieces placed on a floor plan, are covered by made-up data only (`tests/test_place_pieces.py`).
- A pair is searched one way round only.

## Repeat
E2_2: `../slugtrails` (`clips.py E2_2 walk`), `floorsplat run --until link`, `../slugtrails/score.py E2_2 <project> merge` and `link`. apt0:
```
FLAT_WORK=<as in ../rigid_align> COLMAP=<colmap> python flat.py <work folder>
```
