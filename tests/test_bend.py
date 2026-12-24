"""colmap/bend.py: a section is bent when the vertical read from straight edges moves along the video."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from floorsplat.colmap import bend, model as cm


def edges(n=100, tilt=0.0, at=0.5, stray=5, seed=0):
    """Edge planes of a corridor walk: 8 vertical edges per image and a few loose ones; from `at` on the poses are tilted."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = rng.uniform(0, np.pi, 8)
        v = np.stack([np.cos(a), np.sin(a), rng.normal(0, 0.005, 8)], 1)
        s = rng.normal(size=(stray, 3))
        q = np.concatenate([v, s])
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        out.append((q @ Ro.from_euler("x", tilt * (i >= at * n), degrees=True).as_matrix().T, np.full(len(q), 0.2)))
    return [f"f_{i:05d}.jpg" for i in range(n)], out


def test_straight_section():
    r = bend.judge(*edges())
    assert r["bend_deg"] <= 1 and not r["bent"]


def test_bent_section_and_where():
    r = bend.judge(*edges(tilt=10.0, at=0.6))
    assert r["bent"] and abs(r["bend_deg"] - 10) <= 1.5
    assert abs(int(r["at"][2:7]) - 60) <= 3


def test_few_misjudged_images_are_no_bend():
    names, e = edges()
    e[50:53] = edges(tilt=15.0, at=0.0)[1][50:53]
    assert not bend.judge(names, e)["bent"]


def test_nothing_to_judge_by():
    assert "skipped" in bend.judge(*edges(n=10))
    names, e = edges()
    assert "skipped" in bend.judge(names, [(n[:0], ln[:0]) for n, ln in e])


def test_edge_planes_of_a_drawn_line():
    g = np.full((480, 640), 255, np.uint8)
    cv2.rectangle(g, (400, 60), (639, 420), 0, -1)                 # its left side: x = 400
    cam = cm.Camera(1, 1, 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    n, ln = bend.edge_planes(g, cam)
    want = np.cross([80 / 500, 0, 1], [80 / 500, 0.3, 1])
    best = np.abs(n @ (want / np.linalg.norm(want)))
    assert best.max() > 0.9999 and ln[best.argmax()] > 0.4
    assert len(bend.edge_planes(np.zeros((480, 640), np.uint8), cam)[0]) == 0
