# How often are look-alike sections joined by mistake? (2026-12-25, CPU only)

Corridors of one building look alike. A section placed from images alone (no floor plan) has nothing to check the place against, so a wrong join goes unseen.

**Result: two of 50 corridor searches in SlugTrails gave a wrong join (18.8 and 32 m off). Now at least 60% of the matches must agree (`auto_place.MIN_SHARE`, was 50%).
A pair below that with 30 or more matched points is refused outright. No right join in these tests is lost, but the gap is thin.**

## Measured
Every pair of sections within one building or video, by both searches of `placement.auto_place` (60 and 150 images each), against the reference poses.

| Set | Searches | Joined | Wrong (more than 5 m off) |
|---|---|---|---|
| SlugTrails BE_2 and E2_2, corridors | 50 | 4 | 2 |
| The same, sections of different buildings | 60 | 0 | 0 |
| ADVIO, phone videos | 48 | 7 | 1, both sections folded in themselves |
| BundleFusion apt0, a flat | 40 | 31 | 0 |

- Wrong: BE_2 a with d (32 m, 57 matched points, 57% of the matches agree), BE_2 b with c (18.8 m, 37 points, 51%). Both came from the second search (150 images).
- ADVIO 13a with 13f is 15.7 m off with 89% agreeing. Section 13a is folded, so the join can be right for one part of it. **The share cannot see this.**

## The share of agreeing matches
Places with 30 or more matched points, joined or refused, sections folded in themselves left out:

| | Count | Share |
|---|---|---|
| Right (less than 2 m off) | 37 | 74% to 99% |
| Wrong (more than 5 m off) | 10 | 20% to 57% |

Earlier phone tests (`../corridor`) are closer to the limit: a wrong join between two different videos had 59%, a right one 64%. So 60% is what fits all recorded joins, **not a limit tested
on separate data**, and only 5 points lie between the two sides.

A section that is slightly bent loses share. The 31 joins of the flat with section B bent on purpose (`bends.py`; other joins stopped at the 50% limit already):

| Bent by | Joined with 50% | Of these below 60% |
|---|---|---|
| 0 degrees | 31 | 0 |
| 5 degrees | 28 | 0 |
| 10 degrees | 22 | 3 |

## Attaching images one at a time got around it
When the vote is refused, the program used to try the images one by one. That way has no such check. The whole step for the pairs refused for their share (`fallback.py`):

| | Runs | Joined |
|---|---|---|
| Another place fits as well (stopped here before, too) | 7 | 0 |
| BE_2 b with c, 150 images | 1 | 0 |
| BE_2 a with d, 60 and 150 images | 2 | **2, both 32 m off** (8 and 29 images agreed) |

With 60 images the old code did the same: five images are too few for the vote, so it went on one by one. Now refused in both. With fewer than 30 matched points the share says
little, so the one-by-one way stays open there.

## Tried and not used: images that should match but do not
If a join is right, images that stand in the same place and look the same way should match. In the clear cases it works (E2_2 b with f: 479 of 479, BE_2 a with d: 92 of 453).
It fails twice:
- BE_2 b with c, 18.8 m off, still matches 80 of 112 pairs (71%): the corridors look too much alike.
- In a flat walls stand between near cameras, so right joins go down to 51% (first search; near = 1.5 m and 25 degrees in both points).

The limit set beforehand for the flat's second searches (1 m, 20 degrees, 20 or more pairs, less than 40% = wrong) flags no right join, but of the two wrong ones it catches only a with d
(88 of 301); b with c has 70 of 73. Comparing the surfaces both images see instead of their places (`surface.py`) leaves too few pairs in corridors.

## Held-out test (written before anything was measured, 2026-12-25)
The 60% was chosen after seeing all the joins above. Here it is tried on floors that played no part.
- **Data**: the four other SlugTrails floors, in this order: PS_2 (a building not used before), BE_0, E2_3, BE_1 (other floors of the two known buildings). If time runs out, the later ones are left out.
- **Sections**: one per corridor, cut on the walked path alone by the rule of `../slugtrails` (walk arm: standing turns left out), in `../slugtrails/clips.py`. Each registered on its own with default settings.
- **Searches**: every pair within a floor, 60 and 150 images. Right = less than 2 m off, wrong = more than 5 m off (between: listed apart). Folded sections (more than 1 m off inside, for more than 5% of
  the images) are counted apart.
- **Fixed whatever comes out**: 60% of the matches, 30 matched points.

### Result so far: PS_2 (6 sections, 30 searches)
**On this floor the limit did only harm: it stopped no wrong join and lost one of the two right ones.**

| | Joined with 50% | Joined with 60% | Share of the matches at places with 30 or more points |
|---|---|---|---|
| Right places | 4 searches (2 pairs) | **2 (1 pair)** | 54, 60 (59.6), 84, 86% |
| Wrong places, sound sections | 0 | 0 | 46, 66% |
| Wrong places, one section folded (d) | 0 | 0 | 14, 15% |

- **Lost**: b and c, 0.2 m off, refused at 60 images (91 points, 59.6%) and at 150 (220 points, 53.7%). Neither the least number of points nor a second place (20 and 32 points) spoke against it.
- **The highest wrong share, 66%, is above the lost right ones**: a and c, 47 points, 40 m off. The limit lets it pass; it was refused because the matched images stand within 7 cm.
- So right (74% and up before) and wrong (57% and down) overlap here: no share separates them on this floor.
- d and e touch, but d is folded (32 of 221 images off) and does not join either way.
- One floor, two pairs that touch and look the same way.

### BE_0 (5 sections, 20 searches)
**The limit changed nothing here.** No join has less than 60%.

| | Joined with 50% | Joined with 60% | Share of the matches at places with 30 or more points |
|---|---|---|---|
| Right places, sound sections | 2 searches (b and c, 0.1 m off) | 2 | 81, 83% |
| Wrong places, sound sections | 0 | 0 | none |
| With the folded section e | 2 searches (a and e, d and e) | 2 | 63, 85% |

- **e is folded between images 236 and 237 of 500**: each part fits the reference to about 1 cm by itself, but not together. No single placement of it can be right, so the rule above
  (median over the section) gives numbers without meaning: 0.8 m for a and e, 31.7 m for d and e.
- Looked at part by part (added after measuring): **both joins are right for the part they touch.** d lies on images 0 to 236 (median 0.1 to 0.2 m), a on 237 to 499 (0.1 to 0.7 m). The other part is 26 to
  41 m off. So a and d would stand wrong to each other, because of the fold and not because of a look-alike place.
- d and e pass with 63%: again a join at a right place close to the limit.

### E2_3 (7 sections, 42 searches) and BE_1 (8 sections, 56 searches)
| | Joined with 50% | Joined with 60% | Share of the matches at places with 30 or more points |
|---|---|---|---|
| E2_3, right places | 0 | 0 | none |
| E2_3, wrong places | **2 searches (c and g, 103 m off)** | **2** | 10, 13, 66, 66% |
| BE_1, right places | 6 searches (4 pairs) | **5 (3 pairs)** | 29, 34, 52, 58, 77, 83, 85, 97, 98% |
| BE_1, wrong places | 0 | 0 | 12, 92% |

- **c and g of E2_3 are the two stairwells at the opposite ends of the building**, and look the same down to the railing. 433 points, 66%, no second place. No limit below that helps.
- **Lost in BE_1**: e and f, 0.1 m off, 57.6% at 60 images. At 150 images it is refused with either limit (52%, but a second place has half as many points).
- d and f of BE_1 are 39 m off with 92% (82 points); refused because the matched images stand too close together.
- E2_3 b is folded and joins nothing.

### All four floors
148 searches, 26 sections, 3 of them folded. Sound sections only:

| Pairs of sections | Joined with 50% | Joined with 60% |
|---|---|---|
| Right | 7 | **5** |
| Wrong | 1 | 1 |

**The limit stopped no wrong join and lost 2 of 7 right ones** (PS_2 b and c, BE_1 e and f). Between 50 and 60% there are now, over all data, 2 right pairs (these) and 2 wrong ones
(BE_2, where the limit was chosen): the share does not decide in that range. The highest wrong share of a join is 66%, the lowest right one 54%.
So the limit does not hold up. Few pairs touch at all (7 right, 1 wrong), all from one data set.

**What the program does since (2026-12-26):** a place that the vote accepts is used from 50% again, with a warning below 70% to look at it in a viewer. All wrong joins of sound sections so far (51, 57
and 66%) get the warning, and so would the two right ones lost above. 70% was chosen after seeing this, so it only warns. Attaching images one by one, which joined BE_2 a and d 32 m off after the vote
had refused them, stays closed below 60%.

## Limits
- Two wrong joins between sound sections, both in one building. Rates for other buildings can differ.
- The share says nothing about folded sections and nothing about a copy of a room that matches completely.
- Only placing without a start uses the limit and the warning. Link and the floor-plan search check against a start placement and keep 50%.
- The runs of `fallback.py` were made with the limit inside the vote; the 60-image run of BE_2 a with d was repeated with the final code.

## Repeat
Env `FJ` (work folder, see `shared.py`), `COLMAP`, `FLAT_WORK`. `shared.py prep`, `shared.py pairs <list>`, `truth.py`, then `totals.py`, `candidates.py`, `sweep.py`, `surface.py`, `bends.py 0 5 10`,
`fallback.py BE.a BE.d 60 0.6`.
