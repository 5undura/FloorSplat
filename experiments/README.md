# experiments/ (research scripts, not supported)

These scripts are copied only because tests in `tests/` load them (synthetic data generators and helpers).
They are research tools from FloorSplat development, not part of the program: no stable options, no support.

- Many have Korean docstrings and `--help` text.
- Some need data or helper folders that are not in this repository (for example `seethrough/run.py` needs the
  `wall_ab` and `mini3dgs` research folders) and stop with an import or file error.
- `room_place/learned_reloc.py` needs RoMa (`romatch`, MIT) installed separately.

Use `floorsplat` (see README.md and QUICKSTART.md) for real work.
