# Which images the first placement search looks at (2026-12-24, CPU only)

**Result: 60 images spread evenly over each video placed 11 of 12 sections. 60 images mostly from the ends of the videos, the way until
now, placed 7. Both refused all 5 sections that have no right place.** `merge` without a floor plan now samples evenly.
Not yet run on the validation building.

## Test
BundleFusion `apt0` (data, licence and registration: `../rigid_align`). Sections A and B registered separately, then `align_pair`, as in
`auto_place`. Error = median camera distance to the registration of the whole flat.

- **mid**: whole sections. The shared place is in the middle of A; in 2 of 7 also near an end of A.
- **end**: A cut so that it stops at the shared place and, in 2 of 3, B cut so that it starts there.
- **short**: the same, with A stopping sooner: it sees the shared place in only 120 and 160 of its 2,360 and 2,120 frames.
- **no right place**: 4 mirrored copies of B, and one pair that hardly sees the same place.

| Images per section | mid | end | short | No right place, but placed | Error | Time per pair (median, all 17) |
|---|---|---|---|---|---|---|
| 60, ends (before) | **2 of 7** | 3 of 3 | 2 of 2 | 0 of 5 | 0.4 to 1.8 cm | 89 s |
| 60, even (now) | 7 of 7 | 3 of 3 | **1 of 2** | 0 of 5 | 0.4 to 1.3 cm | 89 s |
| 100, even | 7 of 7 | 3 of 3 | 2 of 2 | 0 of 5 | 0.3 to 1.4 cm | 140 s |

- The one that 60 even images miss (22 matched points, 30 needed) is found by the second search, which `auto_place` runs next: 150 even
  images, 20 needed, 1.6 cm.
- 100 images need no second search here, but every section is tried against every placed one, most of which do not touch it, so the
  cheaper first try was kept. `merge.auto_place_images: 100` gives it.
- With 30 images, like videos twice as long, the ends win where the overlap is at the ends (4 of 5 against 2 of 5). So for long
  videos that only overlap briefly at the ends, even sampling is the weaker first try and the second search has to find them.

## Limits
One furnished flat with much texture, one walk, sections of 110 to 1,100 images that overlap each other. Times are from 2 CPU threads
while other work ran on the same machine, so they are rough. White corridors are not tested.
