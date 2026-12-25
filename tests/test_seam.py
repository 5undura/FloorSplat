"""colmap/seam.py: do images filmed right after each other agree with where the model has them?"""
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from floorsplat.colmap import model as cm, seam
from floorsplat.colmap.revisit import PairData


def walk(n=40, turn=0.0, at=20, cut=False, spot=False, seed=0):
    """Straight walk through a cloud of points. The matches are true; in the model the images from `at` on are turned
    about the vertical by `turn` deg around where they start. cut: no matches across `at`. spot: the camera only turns."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-3, 3, 4000), rng.uniform(-1.5, 1.5, 4000), rng.uniform(-2, 16, 4000)])
    images, kp, seen = {}, {}, {}
    for i in range(n):
        R = Ro.from_euler("y", (3 if spot else 0.5) * i, degrees=True).as_matrix()
        c = np.array([0, 0, 0 if spot else 0.2 * i])
        x = (X - c) @ R.T
        vis = np.flatnonzero((x[:, 2] > 0.5) & (np.abs(x[:, 0]) < x[:, 2]) & (np.abs(x[:, 1]) < x[:, 2]))
        kp[i + 1] = x[vis, :2] / x[vis, 2:] + rng.normal(0, 0.0005, (len(vis), 2))
        seen[i + 1] = {int(k): j for j, k in enumerate(vis)}
        if i >= at:
            Q, p = Ro.from_euler("y", turn, degrees=True).as_matrix(), np.array([0, 0, 0 if spot else 0.2 * at])
            R, c = R @ Q.T, Q @ (c - p) + p
        q = Ro.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        images[i + 1] = cm.Image(i + 1, q, -R @ c, 1, f"f_{i:05d}_{i * 4:06d}.jpg")
    pairs = {}
    for a in images:
        for b in range(a + 1, min(a + 13, n + 1)):
            if cut and a <= at < b:
                continue
            both = sorted(seen[a].keys() & seen[b].keys())[:150]
            if len(both) >= 15:
                pairs[a * 1000 + b] = (a, b, np.array([[seen[a][k], seen[b][k]] for k in both], np.uint32))
    m = cm.Model({1: cm.Camera(1, 1, 1000, 1000, np.array([500.0, 500, 500, 500]))}, images, {})
    return m, PairData({i: im.name for i, im in images.items()}, {i: i - 1 for i in images}, kp, pairs)


def look(**kw):
    return seam.judge(*seam.cuts(*walk(**kw)))


def test_right_section_is_quiet():
    for kw in ({}, {"spot": True}):
        r = look(**kw)
        assert r["wrong"] == [] and r["loose"] == [] and r["worst_share"] < 0.2


def test_turned_part_and_where():
    for deg in (12.0, 180.0):
        r = look(turn=deg)
        assert len(r["wrong"]) == 1 and r["loose"] == []
        w = r["wrong"][0]
        assert abs(int(w["before"][2:7]) - 20) <= 2 and abs(w["turn_deg"] - deg) < 3 and w["against"] > w["for"]


def test_turned_on_one_spot():
    assert len(look(turn=60.0, spot=True)["wrong"]) == 1


def test_parts_without_common_matches_are_loose():
    r = look(cut=True, turn=180.0)
    assert r["wrong"] == []
    assert [(p["after"][:7], p["before"][:7]) for p in r["loose"]] == [("f_00019", "f_00020")]


def test_weak_ends_do_not_count():
    r = look(at=2, turn=90.0)
    assert r["wrong"] == [] and r["loose"] == []


def test_few_images_are_not_judged():
    assert "skipped" in look(n=15, at=8)
