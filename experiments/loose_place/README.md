# A place in a section that nothing holds together

## Plan (written before anything was measured, 2026-12-26)
`diagnose` warns "nothing holds the section together at ..." where fewer than 30 matches of images filmed right after each other agree with the model
(`colmap/seam.py`, *loose*). Nothing is done about it. A new case started this: SlugTrails BE_0 e, 500 images in one model, both parts right in themselves
and wrong to each other from image 237 on. That case was known before this plan.

1. **How often is a loose place right?** Every finished registration still on disk with a reference (SlugTrails BE_0, BE_1, BE_2, E2_2, E2_3; largest model of each, retries and
   earlier mappings listed apart), plus the numbers already in `../silent_fold`. A place is *wrong* if the parts on its two sides, each fitted to the reference by itself, are more than 1 m
   or 10 degrees apart (the smaller part moved by the fit of the larger one, median of its images); if a side is too short to fit (under 10 images) the images off are counted instead.
2. **Can it be tied from the video?** At every loose place, right or wrong: the frames `extract` left out around it are added and matched with their neighbours as `colmap/gather.py` does.
   First only: is there now a chain of verified matches from one side to the other? If so, the model is cut there, the larger part kept, and COLMAP goes on from it (`gather.py`, limits
   unchanged). It counts as repaired if fewer images are off, as harmed if more are.
3. **If it cannot be tied**: leave it (as now), or use the larger part only and name the missing seconds. Counted: wrong images avoided, right images lost.

Built in only if it repairs something and harms no section measured. `gather.py`'s limits stay as they are.
