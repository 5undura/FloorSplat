# Is a section bent? (2026-12-24, CPU only)

**Result: `diagnose` now warns when the vertical of door frames and wall corners changes along a section. In ADVIO it found 7 of 11 bent
registrations and warned about 1 of 13 straight ones. Turning the poses back does not straighten a section, but mapping again with another
seed often does, so without a plan `register` now does that by itself (`register.bend_retries`, up to 2 times).**

## Why the vertical
A section can bend at one weak spot with every image registered and a small error. The real bends here were tilted as well as turned,
so "up" is not the same in both parts. `colmap/bend.py` finds straight edges in every image (OpenCV LSD) and looks for the path of the
vertical that most edges agree with, with a price for every change. A warning needs 4.5 degrees.

## Measured
[ADVIO](https://github.com/AaltoVision/ADVIO) videos 13 and 16 to 19, sections and reference as in `../corridor` (CC BY-NC 4.0: only measured with, nothing
of it is here). Bent = at least 5% of the images turned by 5 degrees or more against the reference.

| | Bent: warned | Straight: warned |
|---|---|---|
| First registration, 24 sections | 7 of 11 | 1 of 13 |
| 21 sections registered again with other seeds, 66 runs | 13 of 21 | 3 of 45 |
| `apt0` (`../first_search`), 10 sections, all straight | - | 0 of 10 (highest reading 3.0; 4.1 on a second registration of one) |
| `apt0` tilted on purpose by 5 / 8 / 12 degrees | 31 / 38 / 36 of 40 | - |

- **Found**: every first registration that was off as a whole (median 1.7 to 4.2 m: 13d, 17e, 18a, 19d) and three with a bent end.
- **Missed**: 13a, 16b, 16c and 17a, where only 7 to 17% of the images are off, mostly at one end. A short piece costs less to ignore than to follow.
- **False alarms**: all four are 13f, whose first images show a steel wall that really leans by about 12 degrees.
- **13f was bent in `../corridor`** and came out straight here: registrations differ from run to run.

## Correction: not taken
- **Turning the poses back** so that the vertical stays the same: rotation errors shrank (13d 12.1 to 6.5 degrees), positions did not (4.06 to
  3.96 m, 18a 1.68 to 1.67 m), and the straight 17b went from 0.2 to 1.4 degrees. The turn about the vertical and the size of the
  second part stay wrong.
- **Registering again**: of the 7 warned sections, 14 of 24 runs with another seed came out straight (18d never did). One retry can be as bad
  as the first (19a). Taken up below.

## Mapping again by itself (`register.bend_retries`)
A retry replaces the first mapping only if it reads straight, has at least 95% of its images **and** no larger reprojection error. If none
does, the first stays. Features and matches are reused. New registrations of 27 sections (ADVIO 13, 16 to 19, and 5 and 9, which were not
looked at before), one thread each:

| First mapping | Sections | What happened |
|---|---|---|
| Not warned | 23 | One mapping, as before. 2 of them have a bent end (17a, 5b): still missed |
| Warned, bent | 18d | 1 retry: rotation 26.8 to 1.0 degrees, position p90 25.12 to 0.23 m |
| Warned, bent | 13f, 9b | Every retry read bent or could not be judged: the first stays |
| Warned, straight (false alarm) | 16a | 1 retry, also good: median 0.32 to 0.28 m |

These ran with up to 3 retries. The sections bent in the first table (13d, 17e, 18a, 19a, 19d) came out straight this time: it is chance. So 9
sections were mapped 5 more times each with other seeds, and every order in which those runs could have come was played through. Warned first
mappings, mean over the orders (rotation = p90 against the reference):

| Section | Bent: first | 1 retry | 2 retries | 3 retries | Rotation: first | 2 retries |
|---|---|---|---|---|---|---|
| 16a | 50% | 8% | 0% | 0% | 3.3 | 1.3 |
| 17e | 100% | 40% | 10% | 0% | 14.3 | 1.8 |
| 18a | 100% | 80% | 60% | 40% | 33.8 | 20.7 |
| 18d | 100% | 33% | 7% | 0% | 23.8 | 2.4 |
| 13f | 89% | 89% | 89% | 89% | 12.4 | 12.4 |

- **Never worse**: in no order did the kept mapping lose 0.1 m (median) or 2 degrees against the first.
- **The reprojection error is a second opinion** that does not look at vertical edges: in all 40 pairs of a straight and a bent run of one section the
  straight one had the smaller error. It was found on these runs, so it is not proven on others. Alone it says nothing about a single run.
- **With the finished code** and a first seed known to bend, 16a, 17e, 18a and 18d all came out straight after 1 retry (18a 34.2 to 0.8
  degrees); 13f and 9b kept the first after 2.
- **13f**: the leaning wall is in view and 8 of 9 mappings were bent too. The one good mapping (0.03 m) read 10.4 degrees and had 55 instead of 67
  images, so it was not taken.
- **Time**: 4 to 6 s for the check of about 110 images; 31 to 163 s for each retry, about as long as the first mapping. Only warned sections pay for it.
- **With a plan and route** it is off by default: not measured there, and mapping a long corridor again takes hours. A number turns it on.
- **Not helped**: bends the check misses, and errors of size. One run of 13d was 2.6 m off (median) with 0.4 degrees of rotation and read 1.0.

## Also tried
- **Heading of the walls** (edges along two level directions at right angles, one path as above) to see turns about the vertical: straight
  sections read 8 to 16 degrees (13c, 19b, 19e) at a setting that finds the bends. Not used.
- **Few shared points across a cut in the video**: the bent 13d had its weakest cut at 71% of its median, the straight 13e at 48%, `apt0` down to 1%.
  Says nothing.

## Limits
- A pure turn about the vertical and a change of size are not seen. 19c with another seed was 1.9 m off with 2 degrees of rotation: quiet.
- Leaning walls, stair rails and ramps can cause a false alarm. Without vertical edges the check is skipped.
- Settings were chosen on `apt0` and on ADVIO 13, 16, 17 and 18 (first registration). Only video 19 and the other seeds came after: 19 had 2 bent of 5,
  both found, no false alarm. The seeds repeat the same places, so they are not 66 independent tests.
- 18a reads 5.0, close to the limit. Two buildings and one flat.

## Repeat
Work folder of `../corridor` after its registration: `measure.py map 3`, then `measure.py judge`. `synthetic.py <folder> ...` for the tilted ones.
`retry.py` for what `bend_retries` did, `retry.py order` after `measure.py map 5` for the orders. Videos 5 and 9 were cut into 24 s sections from
second 3, one every 25 s.

## Sources
[Reducing Drift in Structure from Motion using Extended Features](https://arxiv.org/abs/2008.12295) (vanishing points as an absolute direction),
[VP-SLAM](https://arxiv.org/abs/2210.12756), [ADVIO](https://github.com/AaltoVision/ADVIO).
