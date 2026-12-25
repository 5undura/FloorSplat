"""A section placed from images alone needs 60% of the matches to agree: wrong joins had 0.51 to 0.59 (experiments/false_joins)."""
import numpy as np
import pytest
from test_place_pieces import run, shift

from floorsplat.colmap import auto_place, seam_register as sr


def rec(share, method="rigid"):
    return {"method": method, "inliers": 19, "inlier_frac": 1.0, "resid_cm": {"rms": 1.0}, "spread_m": 0.45,
            "rigid": {"votes": 37, "rival": 0, "images_b": 19, "share": share}}


@pytest.mark.parametrize("share, least, ok", [(0.509, 0.6, False), (0.588, 0.6, False), (0.637, 0.6, True), (0.509, 0.0, True)])
def test_share_limit(share, least, ok):
    S, r = sr._judge(np.eye(4), rec(share), sr.Opts(min_share=least, min_spread=0.25))
    assert (S is not None) == ok == r["applied"]
    assert ok or "of the matches agree" in r["reason"]


def test_images_attached_one_by_one_do_not_get_around_it():
    """BE_2 a and d: refused by the vote, then joined image by image, 32 m off. With too few points for a vote that way stays open."""
    few = rec(0.3, None)
    few["rigid"]["votes"] = sr.RIGID_VOTES - 1
    o = sr.Opts(min_share=0.6, min_spread=0.25)
    assert sr._judge(np.eye(4), rec(0.567, None), o)[0] is None
    assert sr._judge(np.eye(4), few, o)[0] is not None and sr.low_share({"reason": "no matches"}, o) is None


def test_both_searches_without_a_start_use_it(monkeypatch, tmp_path):
    seen = []

    def align(exe, a, b, MA, MB, work, opts, *args, **k):
        seen.append((opts.max_images, opts.min_share))
        S, r = sr._judge(shift(1), {**rec(0.55 if opts.max_images > 60 else 0.59), "ref": a.name}, opts)
        return S, {**r, "registered_b": 19}
    import test_place_pieces as tp
    monkeypatch.setattr(tp, "fake_align", lambda join, calls: align)
    out, *_ = run(monkeypatch, tmp_path, ["a", "b"], {})
    assert out["b"]["source"] == "auto_beside" and {n for n, _ in seen} == {60, 150}
    assert {s for _, s in seen} == {auto_place.MIN_SHARE}
