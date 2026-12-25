# Can link's own output say that link should not be trusted?

In [slugtrails](../slugtrails) link turned a start that was 0.69 m off (median) into 3.81 m. This looks for the reason and for a check.

## Result
- **Reason:** a section that link could not attach kept its start, but still went into the full bundle adjustment. It shared a handful of
  look-alike 3D points with the others, and those few points changed the size of the whole section, or bent its neighbour.
- **Fixed:** two sections that share fewer than 50 3D points (`link.min_tracks`, an existing setting) are no longer tied. A section tied to nothing
  goes back to where it was before bundle adjustment, as one piece.
- **New warning:** "link had to bend it to fit", when a section's cameras no longer match its own registration moved as one piece
  (`link.warn_bend`, more than 3% of the section's size and more than 10 cm). It only warns.
- **Not solved:** most sections folded by 180 degrees are not noticed, and a folded section is not repaired.

## Not tying sections by a few points
72 link runs, 79 sections besides the reference ones. Size change by the full bundle adjustment, old code and new code:

| Sections not tied (new code) | Count | Old: size changed by more than 3% | Old: range | New: range |
|---|---|---|---|---|
| All | 19 (18 with an old result) | 10 of 18 | x0.854 to x1.225 | x1.000 to x1.002 |

- BE_2 c with a: 11 shared points made c 22.5% larger. BE_2 f with b: 10 points made f 14% larger and bent b, the section that was right, by 7% of its size
  (now 0.2%).
- Link of BE_2 c and e used to stop with an error: only one image was near the contact, and COLMAP needs two. It now runs.
- In all right attachments the sections shared 71 points or more. Wrong pairs shared 1 to 48, one wrong attachment 100 (BE_2 d on a). That one stays tied,
  but gives the new warning.
- **It can cost something.** In two of the 19 cases the start was nearly right, and in one of them the few points were right too: 0.17 m with the old code,
  0.46 m (the start) with the new one. The other: 0.38 and 0.43 m. Both have the warning that link could not attach the section, as before.

## The bend warning
The limit was chosen on BE_2 only. The other building (E2_2) and the flat were held out.

| What was wrong before link | BE_2 (limit chosen here) | Held out |
|---|---|---|
| Nothing, or a slow drift of 3 degrees and 3% | 0 of 8 | 0 of 15 |
| Start wrong, section fine | 0 of 8 | 0 of 17 |
| Section bent by 25 degrees over its length | 4 of 4 | 5 of 5 |
| Last 40% of the section turned by 180 degrees | 1 of 4 | 2 of 5 |
| Real registrations, bent or folded, start right | 0 of 1 | 0 of 1 |
| Fold and wrong start in one link run (BE_2, 11 sections, not all of them folded) | 1 of 11 | - |

- Largest value without the warning in the first two rows: 0.9% (BE_2) and 1.2% (held out). Smallest in the 25 degree row: 7.3% and 8.9%.
- Folds are missed when the folded part lies outside the overlap: nothing pulls at it, so the section stays as it was. `diagnose` looks for those
  before link.
- The warnings link already had do not separate the cases: 16 of the 23 sections in the first row had one. Their starts were put off by 5 or 8% in
  size on purpose.
- Why warn and not go back to the start: of the 9 sections bent by 25 degrees, 7 came out of the bundle adjustment closer to the reference
  (90th percentile) and 2 farther off.
- Starts wrong by 5 to 8 m or turned by 180 degrees between sections that do overlap were repaired in all 11 such runs of BE_2 and E2_2 (0.03 to 0.38 m left).

## Limits
- **The 3.81 m itself was not reproduced.** With today's code c is not attached to b. In the same six-section link with the starts as reported, b goes
  from 0.79 to 0.18 m (old code) and 0.21 m (new code), so the link from the reason above to that number is likely, not shown.
- The bends and folds in the table are made on purpose, and the two parts of a section come from the same registration. Real ones are less clean.
- 7 of 79 planned runs were not done (time): the flat's pairs F4, F6 and F7, and a second six-section run.
- Repeated runs are not identical. One BE_2 a pair with a bent part ended at 0.49 m with the old and 0.86 m with the new code although nothing was untied there. The
  cause was not looked into.
- Measured before a later change to link on main (sections joined among themselves go along together). Three runs repeated after it
  (BE_ac, E2_bf_good, E2ph_bend) gave the same errors to 1 mm.
- CPU, one thread, COLMAP 4.2.1. No splats were trained.

## Earlier work
Comparing the trajectory before and after optimisation is known from loop closing: RRR (Latif et al., RSS 2012, https://www.roboticsproceedings.org/rss08/p30.pdf),
RTAB-Map's `RGBD/OptimizeMaxError` (https://github.com/introlab/rtabmap/wiki/Robust-Graph-Optimization), and invalid map merges
(https://arxiv.org/abs/2211.03423).

## Data and run
SlugTrails (CC BY 4.0) as prepared in ../slugtrails, BundleFusion apt0 (CC BY-NC-SA, measuring only) as registered in ../rigid_align. In a work folder with `BE_2/p`,
`E2_2/p`, `d/`, a `colmap` program, and next to it `bf/` and the finished link run of E2_2 in `grp/E2_2_walk/p/link` (its features are used again):
```
FS=<checkout of aa2a325> OUT=res python <here>/trials.py    # old code
OUT=res2 python <here>/trials.py                            # new code; add names to run only some
python <here>/compare.py; python <here>/stats.py
```
`base/BE` (features of BE_2) is made by the first BE_2 trial.
