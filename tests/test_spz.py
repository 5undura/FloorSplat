"""spz: PLY -> .spz (compressed export) and `floorsplat export-spz`."""
import base64
import gzip
import json
import struct

import numpy as np
import pytest

from floorsplat import cli, plyio, spz
from test_c_merge import project

# Official encoder (nianticlabs/spz, December 2026, version 3, from_coord RFU = z up) on wavy(12, 3), decompressed
GOLDEN = (
    "TkdTUAMAAAAMAAAAAwwAALaGABH8AOTI/n0OAQcc/83d/5Yz/64+/+w/ATAm/8oVAcLP/4oEAb15AILM/qyWANjK/nt/AKLU/u7V/6QSAXi2"
    "/wBAAcA5/1E+AZzX/3Ig/4H3/2nK/tz/AODD/it4AJ+dAPVZAKAWAYbX/jPxqAyG8ksQ0+gaJYujoaKJaGtZZWKAnpulk5Z1XF5cdXKTpaWe"
    "gIRkWlloiYWhoyshOjZgfXx7Wl81ICEsUk50f4BrQUYlJSNAamZ/dXhULTAgNCz7pM1Pl6FPQUvSyMVqMFI9c7jDJdrIUyXzauGIJCpU/SId"
    "5jVZ61LJ9k7qE2v2z6CocIiIaLBQsFCAsFBwgGCQsFBgsFBQkFCgcLCgUJCgUMCgcFCggJBQkIBQsKCgUFBQsIiQiKCwcKBQsLCwYJCwYGCQ"
    "sKCgUHBQgKBgkJBggJCgUGBgwFCggFhYoIiIkFCwUKCAUKCgcJBwYLCQYLCwYLBQoFBwsGBgoEBwkLBgkHCwYJCwUGhwqLCwUIBoiFBQoFCg"
    "UFBgoGBQsJBgUFBgsKCwgGCwYICwgGBgsKCQQLBgkLCwWHBwgLBYsHCQsHBgkICgoFCAkFBQsGCwYKCAUKCQYMCQcGCwYIBQsGBgsIiIaFBY"
    "sHCgcLCwYLBgsLCgUKCwUICgoLCQYGBQkJBQoHBQgKCQYGCAsGCwYFBQsKCgeFCgUJBgYJCwYIBgcKBwcMCgUJBQsGCQsFCAkECAkKBQoIDA"
    "ULCQUIiIkKioUKBYoFBgsFCQYFBwsFBQsHBQcFCAkLCwYHCwUKCwcFCAoKBwYKBQsLCwUFhYmKhoqICwkIBQsJCwgHCQgFBwsIDAUJBwYLBw"
    "cLBwcHCwUHBQwFBwoHBwgGhoqFiwWLCgULCAoKCQULCwUJCwgMBwgFBQoIBQsFBQkLCAcGCgkHCwUFBQsLCwYGCIaHBQgHCwUGBQkIBgkLCQ"
    "UIBQwICgoFCQgGCgkIBQsJCwQLCAcKCgeJCQYLBQsFBwsFBwcGCAsFBgsGBQkFCggLCgUJCgUMCgcFCQgJBggIBQsA==")


def wavy(n, degree, names=plyio.brush_names):
    """Fixed values without a random generator, so the reference bytes stay valid on every numpy."""
    p = plyio.make(n, names(degree))
    i = np.arange(n)
    for j, k in enumerate(sorted(set(p.names) - {"nx", "ny", "nz"})):
        w = np.sin(1.7 * i + 0.9 * j + 0.3)
        p.data[k] = w * (20 if k in "xyz" else 3 if k == "opacity" else 0.4 if k.startswith("f_rest") else 1)
        if k.startswith("scale_"):
            p.data[k] = -5 + 3 * w
    return p


def raw(path):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8)


@pytest.mark.parametrize("names", [plyio.brush_names, plyio.lichtfeld_names])
def test_matches_the_official_encoder(tmp_path, names):
    ply = plyio.write(tmp_path / "a.ply", wavy(12, 3, names))
    r = spz.write(ply, tmp_path / "a.spz", "z", chunk_rows=5)
    assert (r["count"], r["dropped"], r["degree"]) == (12, 0, 3)
    want = np.frombuffer(base64.b64decode(GOLDEN), np.uint8)
    np.testing.assert_array_equal(raw(tmp_path / "a.spz"), want)


@pytest.mark.parametrize("up, vec", [("z", [0, 0, 1]), ("-y", [0, -1, 0]), ("y", [0, 1, 0])])
def test_up_becomes_plus_y(tmp_path, up, vec):
    p = wavy(1, 0)
    for k, v in zip("xyz", vec):
        p.data[k] = v
    spz.write(plyio.write(tmp_path / "a.ply", p), tmp_path / "a.spz", up)
    b = raw(tmp_path / "a.spz")[16:25].astype(int)
    assert [b[i] + (b[i + 1] << 8) + (b[i + 2] << 16) for i in (0, 3, 6)] == [0, 4096, 0]


def test_unusable_splats_are_left_out(tmp_path):
    p = wavy(6, 1)
    p.data["x"][0], p.data["f_dc_1"][1], p.data["z"][2] = np.nan, np.inf, 5000.0
    r = spz.write(plyio.write(tmp_path / "a.ply", p), tmp_path / "a.spz")
    assert (r["count"], r["dropped"]) == (3, 3)
    assert struct.unpack("<III", raw(tmp_path / "a.spz")[:12].tobytes()) == (spz.MAGIC, 3, 3)
    p.data["x"][:] = np.nan
    with pytest.raises(plyio.PlyError, match="no usable splats"):
        spz.write(plyio.write(tmp_path / "b.ply", p), tmp_path / "b.spz")
    assert not list(tmp_path.glob("b.spz*"))


def test_export_command(tmp_path, capsys, monkeypatch):
    pr = project(tmp_path / "p", ["a"])
    assert cli.main(["export-spz", str(pr.root)]) == 1
    assert "no result yet" in capsys.readouterr().err

    ply = plyio.write(pr.building_ply, wavy(12, 2))
    assert cli.main(["export-spz", str(pr.root)]) == 0
    assert "(up axis z)" in capsys.readouterr().out
    upright = raw(pr.merged / "building.spz")

    # a lone section merge could not level keeps COLMAP's y-down axes
    pr.layout_json.write_text(json.dumps({"sections": {"a": {"source": "single"}}}), encoding="utf-8")
    monkeypatch.setattr(spz, "OLD_READER_LIMIT", 5)
    out = tmp_path / "x" / "b.spz"
    assert cli.main(["export-spz", str(pr.root), "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "(up axis -y)" in said and "10 million" in said
    assert not np.array_equal(raw(out), upright)

    assert cli.main(["export-spz", str(pr.root), "--out", str(ply)]) == 2       # never over the PLY
    assert plyio.read_header(ply).count == 12


def test_export_with_fewer_splats(tmp_path, capsys, monkeypatch):
    from pathlib import Path

    from floorsplat.colmap import runner
    pr = project(tmp_path / "p", ["a"])
    ply = plyio.write(pr.building_ply, wavy(12, 2))
    cmd = ["export-spz", str(pr.root), "--keep", "50%"]
    monkeypatch.setattr("shutil.which", lambda t: None)
    assert cli.main(cmd) == 1 and "npm install" in capsys.readouterr().err

    calls = []

    def tool(args, log_file=None, **kw):
        calls.append([str(x) for x in args])
        if len(calls) > 1:
            plyio.write(Path(args[-1]), wavy(6, 2))
        return runner.ToolResult(0 if len(calls) > 1 else 1)
    monkeypatch.setattr("shutil.which", lambda t: t)
    monkeypatch.setattr(runner, "run", tool)
    out = pr.merged / "building_50.spz"
    assert cli.main(cmd) == 1 and "splat-transform failed" in capsys.readouterr().err and not out.exists()
    assert cli.main(cmd) == 0 and "6 splats" in capsys.readouterr().out
    assert calls[1][calls[1].index("--decimate-adaptive") + 1] == "50%" and "--ply-logit-opacity" in calls[1]
    assert struct.unpack("<III", raw(out)[:12].tobytes())[2] == 6
    assert plyio.read_header(ply).count == 12 and not list(pr.merged.glob(".building*"))
    with pytest.raises(SystemExit):
        cli.main(["export-spz", str(pr.root), "--keep", "100"])
