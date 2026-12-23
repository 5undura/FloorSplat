"""fill.wall_solid: opaque discs behind the walls, coloured with what shines through (fillcore/solid_wall.py)."""
import json

import cv2
import numpy as np
import pytest

from floorsplat import plyio
from floorsplat.colmap import model as cm
from floorsplat.fillcore import solid_wall as sw
from floorsplat.walls import planes as wp
from test_c_fill import COLOR, ROOM, make_model, run_fill, surface_points
from test_c_fill_walls import project_without_x0_wall, room_plan, splats, write_planes

PHOTO, FRONT = np.array(COLOR) / 255, np.array([0.9, 0.3, 0.1])


@pytest.fixture()
def room(tmp_path):
    make_model(tmp_path / "sparse" / "0", tmp_path / "images")
    return cm.read_model(tmp_path / "sparse" / "0"), tmp_path / "images"


def faint_room(alpha=0.35):
    """Walls of half-opaque splats whose own colour is not the photo's."""
    t = splats(surface_points(0.05, np.random.default_rng(2)))
    for i in range(3):
        t.data[f"scale_{i}"] = np.log(0.04)
        t.data[f"f_dc_{i}"] = (FRONT[i] - 0.5) / plyio.SH_C0
    t.data["opacity"] = np.log(alpha / (1 - alpha))
    return t


def see(ply, im, K=(60.0, 60.0, 32.0, 24.0), w=64, h=48):
    return sw.front(sw._splat_arrays(ply), im.R, im.center, K, w, h, np.full(w * h, 1e9))


def test_layer_closes_the_wall_and_keeps_the_picture(room):
    m, img = room
    pl = wp.planes_from_plan(room_plan(door=False), ["r"])
    t = faint_room()
    out, info = sw.solid_wall(t, pl, [p.id for p in pl], m, img)
    assert out.n == info["added"] > 1000 and out.names == t.names and (out.opacity() > 0.98).all()
    K = sw_intrinsics(m)
    im = sorted(m.images.values(), key=lambda i: i.name)[3]
    (c0, T0), (c1, T1) = see(t, im, *K), see(plyio.concat([t, out]), im, *K)
    ph = plyio.GaussianPly(out.data.copy(), [])
    for i in range(3):
        ph.data[f"f_dc_{i}"] = (PHOTO[i] - 0.5) / plyio.SH_C0
    c2, _ = see(plyio.concat([t, ph]), im, *K)
    assert T0.mean() > 0.05 and T1.max() < 0.05                                 # was see-through, is closed
    assert np.abs(c1 - PHOTO).mean() < 0.6 * np.abs(c2 - PHOTO).mean()          # better than photo-coloured discs


def sw_intrinsics(m):
    from floorsplat.walls.seed import camera_intrinsics
    cam = next(iter(m.cameras.values()))
    return camera_intrinsics(cam), cam.width, cam.height


def test_discs_stand_behind_the_planes_and_clear_of_doors(room):
    m, img = room
    pl = wp.planes_from_plan(room_plan(), ["r"])
    out, _ = sw.solid_wall(faint_room(), pl, [p.id for p in pl], m, img)
    for p in pl:                                                                # nothing inside the room
        assert p.signed_dist(out.xyz).min() > -20 and not (np.all([q.signed_dist(out.xyz) > 1e-3 for q in pl], 0)).any()
    w0 = next(p for p in pl if p.id == "r:w0")
    X = out.xyz[np.abs(w0.signed_dist(out.xyz) + sw.BEHIND) < 1e-3]
    uv, (u0, u1, v0, v1) = w0.uv(X), w0.holes[0]
    assert len(uv) and not ((uv[:, 0] > u0 - 0.1) & (uv[:, 0] < u1 + 0.1) & (uv[:, 1] < v1 + 0.1)).any()


def test_edge_cells_only_behind_a_neighbouring_wall():
    """At an inner corner the two layers meet; at an outer corner nothing may stick out into the other corridor."""
    def wall(i, n, o, U):
        n, o, U = (np.array(x, float) for x in (n, o, U))
        return wp.Plane(i, "wall", "r", n, float(n @ o), o, U, np.array([0, 0, 1.0]), (2.0, 2.0))
    a = wall("a", (0, 1, 0), (0, 0, 0), (1, 0, 0))                              # y = 0, x 0..2, room at y > 0
    inner = wall("b", (-1, 0, 0), (2, 0, 0), (0, 1, 0))                         # x = 2, room at x < 2
    outer = wall("c", (1, 0, 0), (2, -2, 0), (0, 1, 0))                         # x = 2, y -2..0, room at x > 2
    mid = lambda s: s.X[s.on & (s.X[:, 2] > 0.5) & (s.X[:, 2] < 1.5)][:, 0].max()  # noqa: E731
    assert mid(sw._Sheet(a, [inner], 0.05, 0.05)) > 2.0 > mid(sw._Sheet(a, [outer], 0.05, 0.05))


def test_niche_stays_open(room):
    """A camera that saw a registered point beyond the wall: the layer stays open there."""
    m, img = room
    pl = wp.planes_from_plan(room_plan(door=False), ["r"])
    w1 = next(p for p in pl if p.id == "r:w1")
    im = next(iter(m.images.values()))
    aim = w1.point(1.5, 1.2)
    m.points[10 ** 6] = cm.Point3D(10 ** 6, im.center + 1.3 * (aim - im.center), np.zeros(3, np.uint8), 0.5,
                                   np.array([[im.id, 0]], np.uint32))
    out, info = sw.solid_wall(faint_room(), pl, ["r:w1"], m, img)
    assert info["carved"] > 5 and np.linalg.norm(out.xyz - aim, axis=1).min() > 0.1


def test_held_out_photos_are_not_used(room):
    m, img = room
    pl = wp.planes_from_plan(room_plan(door=False), ["r"])
    names = {im.name for im in m.images.values()}
    held = set(sorted(names)[::2])
    for n in held:
        cv2.imwrite(str(img / n), np.zeros((48, 64, 3), np.uint8))
    out, info = sw.solid_wall(splats(np.zeros((1, 3)) + 50), pl, [p.id for p in pl], m, img, exclude_names=held)
    rgb = 0.5 + plyio.SH_C0 * np.stack([out.data[f"f_dc_{i}"] for i in range(3)], 1)
    assert info["views"] == len(names - held) and np.allclose(rgb, PHOTO, atol=0.03)
    assert sw.solid_wall(faint_room(), pl, ["r:w1"], m, img, exclude_names=names)[0].n == 0


@pytest.mark.slow
def test_fill_stage_uses_it_only_when_asked(tmp_path):
    pr, paths, n = project_without_x0_wall(tmp_path)
    write_planes(paths, {})
    pr.cfg.fill.walls = "fitted"
    assert pr.cfg.fill.wall_solid is False
    pr.cfg.fill.wall_solid = True
    res, paths, _ = run_fill(pr)
    assert res.ok, res.message
    info = json.loads((paths.fill / "fill.json").read_text(encoding="utf-8"))
    assert info["wall_backdrop"]["mode"] == "solid"
    add = plyio.read(paths.fill_ply).data[n:]
    assert (np.abs(add["x"] - (ROOM[0] - sw.BEHIND)) < 1e-3).sum() > 500
