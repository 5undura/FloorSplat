# Noise behind the walls

Walls look see-through because training only checks the final colour: a few faint layers in front of fog can give the
right one. Here opaque splats of random colour stand just behind the walls while training, so anything that shines
through is wrong. They are never part of the result. Idea: [Noise Guided Splatting](https://arxiv.org/abs/2510.15736);
no code taken from it.

- `src/floorsplat/walls/noise.py` places the splats (door holes and places a camera saw through stay clear).
- `run.py` compares plain finetuning with it on one finished section (see its first lines).
- `brush-noise.patch` adds `--noise-ply`, `--noise-start-iter`, `--noise-end-iter` to Brush 0.3.0: new colours every
  step. Without the patch, `run.py` does it with the released Brush in short runs, with new colours in each.

## Build the patched Brush (Windows: Visual Studio Build Tools with C++, and rustup)

```
git clone -c core.autocrlf=false --branch v0.3.0 https://github.com/ArthurBrussee/brush
cd brush
git apply <FloorSplat>\experiments\noise_wall\brush-noise.patch
cargo build --release --locked -p brush-app
```

Result: `target\release\brush_app.exe`, for `run.py --arms patched --brush-noise <that file>`. Keep the released Brush in
`project.yaml`. Built and run on Linux only so far. Brush is Apache-2.0; the changed files say so.

## First test (2026-12-23, one run each)

A made-up room at 160 x 120 pixels, software rendering, with a second layer of the same colour 20 cm behind every wall.
Wall opacity = accumulated opacity of what is in front of the noise, over 12 held-out views.

| Run | Wall opacity, mean (5th percentile) | Pixels under 0.95 | PSNR |
|---|---|---|---|
| 2,000 steps, Brush 0.3.0 | 0.866 (0.607) | 69.6% | 24.30 |
| 2,000 steps with noise | 0.984 (0.934) | 6.9% | 23.82 |
| first row + 400 plain steps | 0.861 (0.577) | 68.8% | 24.32 |
| first row + 400 steps with noise | 0.959 (0.860) | 24.1% | 23.18 |
| first row + 400 with noise + 300 without | 0.950 (0.823) | 30.0% | 23.71 |

- It costs picture quality (0.5 to 1.1 dB here); steps without noise at the end win part of it back.
- The share of splats under 50% opacity does not fall: walls get opaque by stacking faint splats. Judge by accumulated
  opacity (`wall_seethrough.vr`), not by that share.
- Not measured yet: a real building, GPU speed.
