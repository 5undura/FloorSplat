# A solid layer behind see-through walls (2026-12-24, CPU only)

**Result on made-up rooms: wall opacity 0.86 -> 0.996 without any training, for 0.2 to 0.4 dB of held-out PSNR. Not run on a real
building, so `fill.wall_solid` is off by default.**

## Idea
A trained wall is often a few faint splats with other faint splats behind them. The sum is right from the filmed path, but with two
eyes or in motion you look into the wall. The normal backdrop closes only places with less than half coverage, in photo colours.
Closing everything in photo colours spoils the picture: behind a half-opaque wall belongs the colour that completes the photo, not
the colour of the wall itself. `src/floorsplat/fillcore/solid_wall.py` works that colour out per disc from the photos (least squares:
photo = splats in front + what they let through x disc) and lays one closed layer 5 cm behind every fitted wall, floor and ceiling.
Door holes stay open, and so do places where a camera saw a registered point beyond the wall.

The goal is that of [Noise Guided Splatting](https://arxiv.org/abs/2510.15736) (`../noise_wall`), which changes training. No
paper found does it this way afterwards; none was copied.

## Numbers
`measure.py` makes the room (4 x 3 x 2.5 m, 96 photos of 160 x 120), Brush 0.3.0 trained it for 2,000 steps (`--sh-degree 1
--eval-split-every 8`), and the script draws and scores. Opacity = accumulated, up to 10 cm behind the wall surface, over 24 made-up
views nearer to the walls (mean, 5th percentile in brackets).

| Trained splats | Layer | Held-out PSNR | Nearer views | Wall opacity | Pixels under 0.95 |
|---|---|---|---|---|---|
| double wall, run 1 | none | 24.40 | 23.94 | 0.864 (0.611) | 70.8% |
| | **solid, 5 cm** | 24.12 | 23.93 | 0.996 (0.989) | 0.4% |
| | solid, 8 cm | 24.34 | 23.97 | 0.997 (0.990) | 0.2% |
| | same discs, photo colours | 23.56 | 23.63 | 0.996 (0.989) | 0.4% |
| double wall, run 2 | none | 24.71 | 24.03 | 0.860 (0.592) | 71.1% |
| | **solid, 5 cm** | 24.32 | 23.94 | 0.996 (0.989) | 0.4% |
| | same discs, photo colours | 23.78 | 23.64 | 0.996 (0.989) | 0.4% |
| single wall | none | 24.29 | 24.30 | 0.966 (0.886) | 22.0% |
| | **solid, 5 cm** | 24.11 | 24.15 | 0.999 (0.997) | 0.1% |
| | same discs, photo colours | 23.49 | 23.64 | 0.999 (0.997) | 0.1% |
| double wall, trained with noise | none | 23.93 | 22.86 | 0.985 (0.941) | 6.2% |

- With all planes placed 3 cm wrong (each towards the room or away, at random), run 1 loses 0.40 dB instead of 0.28.
- 8 cm costs less, but real walls between two rooms can be about 10 cm thick, and the VR check counts only 5 cm.
- Drawing one photo at 320 x 180 takes 1.4 s per million splats on one core; up to 120 photos are used.

## Limits
Two made-up rooms, tiny photos; `PRIOR` was set on these same runs. The wall splats themselves stay faint: the share of splats under 50%
opacity hardly moves. The layer is 5 cm behind the wall, so some depth error remains. It needs fitted planes in plan coordinates.
A real window or glass door with no registered points behind it would be closed. Whether joint training keeps the layer opaque is not tested.

First thing to try on a real section: `fill: {wall_solid: true}`, `--rerun fill`, then `../seethrough/measure.py <fill_ply> ... --vr`.
