# When the plan leaves several places open: can the images choose? (2026-12-25, CPU only)

**Result: not built in. Sections that are still unsure after the image search share almost no view with the others, so there is nothing for the
images to decide. On 11 real sections it settled none and took away no warning. On made-up floors with perfect matching it put 3 more of 198
right when only clear answers count. As a check on a finished placement the same test is strong, see below.**

## The idea
`placement.plan_search` lists the places a section fits (`../plan_turn`). Each place predicts which images of two sections stand within 2 m of
each other and look the same way (30 degrees). If 20 or more pairs are predicted and fewer than half match (15 verified matches), one
of the two places is wrong. The sections of a floor are chosen together: plan scores minus 1 per contradiction. Clear = every combination within 0.05 of the
best one (the limit of the existing warning) agrees.

## Real sections (SlugTrails BE_2 and E2_2, 6 + 5 sections, plan = corridor boxes)
- **Images already go first**, and join the one pair that shares a clear view (E2_2 b and f). Of the 9 sections with an ambiguity warning or a poor fit, two are right
  already and two more (E2_2 d, BE_2 f) have the right place within 0.05 of the best. With all others at their true place, no place of d
  predicts a shared view, and for f the images rule out only places further down the list, not the wrong one on top (26 m off).
- Chosen together, one section of 11 moves: E2_2 h, from 6.7 m and 90 degrees off to 2.1 m and 2 degrees. It is not clear: turning section a by 180 degrees
  instead costs only 0.02 more. So nothing changes under the rule above, and every warning stays.
- b and f as one group: the group stays 6.3 m off, no contradiction.

## Made-up floors (`simulate.py`, floors 300 to 399, 400 sections, hard)
Matching is perfect here: two images match if they really see the same place. So this is the most the idea can give.

| 198 sections that share no view with another | Right, no warning | Right, warned | Wrong, warned | Wrong, no warning |
|---|---|---|---|---|
| plan alone | 112 | 63 | 22 | 1 |
| best combination | 125 | 57 | 15 | 1 |

- Best combination, clear or not: 8 more right, 1 right one broken (0.1 to 5.5 m). Only clear answers: 3 more right, none broken, 13 warnings fewer.
- The other 202 share a view; images join those before the plan is asked.

## The test itself is good
Five pairs that truly share a view (one each of BE_2 and E2_2, three of ADVIO). At the true place 10 of 10, 1,472 of 1,495, 36 of 36, 56 of 56 and 117 of 117 predicted
pairs match, **also in the two pairs the image search refuses** (BE_2 a/b, ADVIO 17b/17c). With made-up errors on top (`share.py`: shift as below, 5 degrees, size 0.85 to 1.1):

| Section shifted by | Cases with 20 or more predicted pairs | Fewer than half match |
|---|---|---|
| up to 2 m | 584 | **0** (lowest 73%) |
| 3 to 6 m | 78 | 18 |
| 6 to 15 m | 30 | 26 |

It says nothing about a section turned by 180 degrees in the same corridor: then no images look the same way. The half was set after seeing these pairs, so they
are not an independent test.

## The places as starts for the image alignment (`start.py`)
Also tried, as the layout search does it, on three pairs. **A good start is not safer than none.** ADVIO 17b/17c, same doors:

| Start | Matched points | Images | Outcome |
|---|---|---|---|
| near the true place | 60, all agree | 4 | refused, 1.62 m from the start (limit 1.5) |
| 8 m along the corridor | **117**, 64% agree | 18 | refused, 2.26 m from the start |

The wrong start collects more points than the right one; only the 1.5 m limit stopped it. 13d/13e was placed from the right start (0.61 m) and refused from the wrong ones; the image
search joins that pair anyway. BE_2 a/b (b is folded) was never placed.

## Limits
Two real floors, one walk each. Hand-drawn routes, doors in the plan and furnished rooms were not tried. The made-up floors have no look-alike matches.

## Repeat
`alternatives.py` first (writes `cand.pkl`), then `at_alternatives.py`, `together.py 0.05`, `share.py 2 30`, `start.py v17b v17c`, all in one folder. They need the matches of `../false_joins` (env
`FJ`), `start.py` also env `COLMAP`. `simulate.py 300 100` needs nothing.
