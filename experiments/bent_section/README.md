# Is a section bent? (2026-12-24, CPU only)

**Result: `diagnose` now warns when the vertical of door frames and wall corners changes along a section. In ADVIO it found 7 of 11 bent
registrations and warned about 1 of 13 straight ones. It cannot straighten a section: turning the poses back did not bring them nearer.**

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
- **Registering again**: of the 7 warned sections, 14 of 24 runs with another seed came out straight (18d never did). It doubles the time and
  one retry can be as bad as the first (19a), so it is only advice in the warning.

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

## Sources
[Reducing Drift in Structure from Motion using Extended Features](https://arxiv.org/abs/2008.12295) (vanishing points as an absolute direction),
[VP-SLAM](https://arxiv.org/abs/2210.12756), [ADVIO](https://github.com/AaltoVision/ADVIO).
