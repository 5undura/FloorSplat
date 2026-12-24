# Letting parts of a section vote separately (2026-12-24, CPU only)

**Result: not built in. Parts that disagree refused no wrong placement that today's rules let through, and they also disagree on a right one.
Parts that agree can agree on a wrong place, so they cannot replace the 50% share limit either.** No code changed.

## Idea
When images place section B on A, all matches vote together. Here B's matched images are also cut into 3 or 4 consecutive parts, and
each part votes alone on the same matches (`rigid_align.align`, no new matching). A part counts only with 10 votes, 3 images and a
rival under half its votes; otherwise it abstains. Two parts agree within 0.75 m, 20 degrees and 1.25 times in size. Cut by image
number and by equal numbers of matches.

## Real pairs
BundleFusion `apt0`, 17 pairs (12 right, 5 with no right place; `../first_search`), and 11 pairs of ADVIO corridor sections, 7 from
one video and 4 across videos (`../corridor`; 60 even images, three pairs also with 150). ADVIO is CC BY-NC 4.0: measured only.

| | Today | Parts |
|---|---|---|
| Placed (11 `apt0`, 2 ADVIO), all right | accepted | no disagreement in any |
| 5 `apt0` pairs with no right place | refused | every part abstains |
| 17b:17c, whole vote 11 m off | refused (share 33%, rival) | disagree: one part right (0.8 m), one or two parts 10 to 11 m off |
| 19c:19d, whole vote right (1.5 m) | refused here (rival 71 of 115); accepted in the `../corridor` run (57 of 121) | **disagree, with one part 12 m off: a veto would stop a right placement whenever today's rules pass it** |
| 13d:17c, 150 images, wrong place | refused (share 40%) | **two parts agree on the wrong place** (4 parts by image number) |

- A veto gains nothing on these pairs: every pair it stops is already refused.
- Accepting on two agreeing parts lets a wrong corridor in. With three agreeing parts no wrong pair passed, but among the refused real
  pairs it gained only one, which the second search already finds. In 17b:17c two of the three confident parts share the wrong place, one short.
- 17b:17c: the part next to 17b was right, the others were not. Nothing in the votes says which one to believe (141 votes against 186).

## Bent sections
13a:13f, which once started 10.9 m off, could not be repeated: in the new registration the shared part of 13f fits within 0.3 m
(median; largest 0.4 m; turned 11 degrees), and the pair is refused for too few votes (18; 26 with 150 images). So bends were made: the 12 right `apt0`
pairs with B turned steadily by 10 and 22 degrees over its length.

| Bend | Accepted today | Error where B touches A: whole / best part (median) | Largest error: whole / best part (median) | Pairs with parts that disagree |
|---|---|---|---|---|
| 0 | 11 of 12 | 0.9 / 0.7 cm | 2 / 2 cm | 0 |
| 10 | 5 of 12 | 3.4 / 2.0 cm | 18 / 16 cm | 0 |
| 22 | 1 of 12 | 6.1 / 4.1 cm | 37 / 35 cm | 0 |

(4 parts by image number; best part = most votes.) A start from one part is 1 to 2 cm better where the sections touch, and no
better at the far end, which is where a bent section is off. Parts of a bent section still agree, so they do not warn of a bend either.
What a bend does show is a lower share: right but bent sections are refused. Three agreeing parts would take 16 of the 18 refused
bent pairs, but only made bends say so.

## Limits
Few pairs with look-alike places (three: 17b:17c, 13d:17c and 19c:19d), and one flat for the bends, too small for a bend to move the far end by
metres. That 13d:17c is wrong was judged by eye. Limits for "confident" and "agree" were set once, not tuned.

## Repeat
Wrap `rigid_align.align` in `../first_search/run.py` and `../corridor/pairs.py` to pickle its arguments and answer (format: top of
`chunks.py`), then `chunks.py table|detail|bend <dumps>`.
