"""navmap: 2D floor map from semi-transparent splats, and `floorsplat export-nav`."""
import cv2
import numpy as np
import pytest
import yaml

from floorsplat import cli, navmap, plyio
from test_c_merge import project


def sheet(rng, x, y, z, alpha=0.3, sigma=0.06, layers=5, spread=0.02):
    """Splats covering a flat sheet: one of the ranges x, y, z is a single value (the normal). Several faint layers,
    like a trained wall. -> rows (x, y, z, scales, quaternion, opacity logit)."""
    lo, hi = np.array([x, y, z], float).T if all(np.ndim(v) for v in (x, y, z)) else (
        np.array([np.min(v) for v in (x, y, z)], float), np.array([np.max(v) for v in (x, y, z)], float))
    ax = int(np.argmin(hi - lo))
    u, v = [i for i in range(3) if i != ax]
    step = sigma * 1.5
    g = np.stack(np.meshgrid(np.arange(lo[u], hi[u] + 1e-9, step), np.arange(lo[v], hi[v] + 1e-9, step)), -1).reshape(-1, 2)
    P = np.zeros((len(g) * layers, 3))
    P[:, [u, v]] = np.tile(g, (layers, 1)) + rng.normal(0, 0.01, (len(P), 2))
    P[:, ax] = lo[ax] + rng.normal(0, spread, len(P))
    s = np.full((len(P), 3), sigma)
    s[:, ax] = 0.004
    q = np.tile([1.0, 0, 0, 0], (len(P), 1))
    return np.c_[P, np.log(s), q, np.full(len(P), np.log(alpha / (1 - alpha)))]


def ply_of(parts):
    A = np.concatenate(parts)
    p = plyio.make(len(A), plyio.brush_names(0))
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity"]
    for i, k in enumerate(names):
        p.data[k] = A[:, i]
    return p


def rooms(extra=()):
    """Room A (0..4 x 0..4) and B (4..8 x 0..4) joined by a door at y 1.5..2.5, C (8..11) closed. A table in B."""
    r = np.random.default_rng(0)
    H = (0.0, 2.6)
    parts = [sheet(r, (0, 11), (0, 4), 0.0, sigma=0.3), sheet(r, (0, 11), (0, 4), 2.6, sigma=0.3),
             sheet(r, (0, 11), 0.0, H), sheet(r, (0, 11), 4.0, H), sheet(r, 0.0, (0, 4), H), sheet(r, 11.0, (0, 4), H),
             sheet(r, 8.0, (0, 4), H), sheet(r, 4.0, (0, 1.5), H), sheet(r, 4.0, (2.5, 4), H),
             sheet(r, 4.0, (1.5, 2.5), (2.05, 2.6)),                       # above the door
             sheet(r, (6, 7), (0.5, 1.3), 0.75), sheet(r, (1, 2), (3, 3.5), 1.9)]      # table top; a lamp overhead
    haze = np.zeros((60, 11))
    haze[:, :3] = r.uniform([0.3, 0.3, 0.3], [7.7, 3.7, 1.1], (60, 3))
    haze[:, 3:6], haze[:, 6], haze[:, 10] = np.log(0.15), 1, -3.5          # 3% opaque blobs in the air
    return ply_of([*parts, haze, *extra])


def walk():
    x = np.arange(1.0, 7.01, 0.1)
    return np.c_[x, np.full(len(x), 2.0), np.full(len(x), 1.5)]


def at(m, x, y):
    H = m.grid.shape[0]
    return int(m.grid[H - 1 - int((y - m.origin[1]) / m.cell), int((x - m.origin[0]) / m.cell)])


def test_floor_is_the_surface_seen_from_above_not_a_thicker_layer_below():
    r = np.random.default_rng(1)
    m = navmap.build(rooms([sheet(r, (0, 11), (0, 4), -0.15, sigma=0.3, layers=15)]), walk())
    assert abs(m.stats["floor_z"]) < 0.03 and m.stats["path_through_obstacles"] == 0
    assert at(m, 0.5, 0.5) == navmap.FREE and at(m, 6.5, 0.9) == navmap.OCCUPIED


def test_rooms_door_table_and_unreached_room():
    ply = rooms()
    assert (ply.opacity() < 0.5).all()                                    # nothing in it is opaque
    m = navmap.build(ply, walk())
    assert abs(m.stats["floor_z"]) < 0.02 and m.stats["camera_height"] == pytest.approx(1.5, abs=0.02)
    for x, y in [(0.5, 0.5), (3.5, 3.5), (4.0, 2.0), (7.5, 3.5), (1.5, 3.2)]:    # rooms, doorway, under the lamp
        assert at(m, x, y) == navmap.FREE, (x, y)
    for x, y in [(4.0, 0.7), (4.0, 3.3), (8.0, 2.0), (6.5, 0.9), (0.0, 2.0)]:    # walls, table
        assert at(m, x, y) == navmap.OCCUPIED, (x, y)
    assert at(m, 9.5, 2.0) == navmap.UNKNOWN                              # room C: floor seen, never entered
    assert m.stats["free_m2"] == pytest.approx(29.4, abs=0.5)             # 32 - table 1.0 - one cell along 32 m of wall
    assert m.stats["path_through_obstacles"] == 0 and navmap.warnings(m) == []


def test_a_wall_across_the_path_is_reported_but_kept_open():
    r = np.random.default_rng(1)
    m = navmap.build(rooms([sheet(r, (2, 2.6), (0, 4), 0.6), sheet(r, 3.0, (0, 4), (0, 2.6))]), walk())
    assert at(m, 3.0, 2.0) == navmap.FREE and at(m, 3.0, 3.0) == navmap.OCCUPIED
    assert any("camera path runs through obstacles" in w for w in navmap.warnings(m))


def test_robot_height_decides_what_blocks():
    assert at(navmap.build(rooms(), walk(), height=0.5), 6.5, 0.9) == navmap.FREE        # drives under the table top
    with pytest.raises(ValueError, match="robot height"):
        navmap.build(rooms(), walk(), height=0.2)


def nav2_trinary(folder):
    """What Nav2 map_server makes of the files (map_io.cpp, trinary mode): 0 free, 100 occupied, -1 unknown."""
    y = yaml.safe_load((folder / "nav_map.yaml").read_text())
    img = cv2.imdecode(np.fromfile(folder / y["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
    occ = np.float32(255 - img.astype(np.float32)) / np.float32(255)
    out = np.full(img.shape, -1)
    out[occ >= np.float32(y["occupied_thresh"])] = 100
    out[occ <= np.float32(y["free_thresh"])] = 0
    return out, y


def test_files_read_back_the_way_nav2_does(tmp_path):
    m = navmap.build(rooms(), walk())
    files = navmap.write(m, tmp_path, walk())
    assert sorted(f.name for f in files) == sorted(f.name for f in tmp_path.iterdir())
    got, y = nav2_trinary(tmp_path)
    for value, grey in ((0, navmap.FREE), (100, navmap.OCCUPIED), (-1, navmap.UNKNOWN)):
        np.testing.assert_array_equal(got == value, m.grid == grey)
    assert y["resolution"] == 0.05 and y["origin"] == pytest.approx([*m.origin, 0], abs=1e-3)


def test_export_command(tmp_path, capsys, monkeypatch):
    pr = project(tmp_path / "p", ["a"])
    assert cli.main(["export-nav", str(pr.root)]) == 1
    plyio.write(pr.building_ply, rooms())
    pr.layout_json.write_text('{"sections": {"a": {"source": "auto_frame", "matrix_4x4": '
                              '[[0,-1,0,5],[1,0,0,0],[0,0,1,0],[0,0,0,1]]}}}', encoding="utf-8")
    assert cli.main(["export-nav", str(pr.root)]) == 1                    # no camera model
    assert "no camera model" in capsys.readouterr().err
    M = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    monkeypatch.setattr("floorsplat.scope.camera_centers", lambda p: (walk() - [5, 0, 0]) @ M)    # section coordinates
    assert cli.main(["export-nav", str(pr.root), "--cell", "0.1"]) == 0
    said = capsys.readouterr().out
    assert "m2 free" in said and "warning" not in said
    got, y = nav2_trinary(pr.root / "nav")
    assert y["resolution"] == 0.1 and (got == 0).sum() * 0.01 == pytest.approx(27.7, abs=0.5)      # one 0.1 m cell along the walls
