"""Sections placed from images alone: joined from half of the matches on, with a warning below 70%; attaching images one by one needs 60%
(experiments/false_joins: refusing joins below 60% stopped no wrong one on unseen floors and lost 2 of 7 right ones)."""
import numpy as np
import pytest
from test_place_pieces import run, shift

from floorsplat.colmap import auto_place, seam_register as sr


def rec(share, method="rigid"):
    return {"method": method, "inliers": 19, "inlier_frac": 1.0, "resid_cm": {"rms": 1.0}, "spread_m": 0.45,
            "rigid": {"votes": 37, "rival": 0, "images_b": 19, "share": share}}


@pytest.mark.parametrize("share, method, ok", [(0.537, "rigid", True), (0.576, "rigid", True), (0.567, None, False), (0.637, None, True)])
def test_share_limit_is_for_images_attached_one_by_one(share, method, ok):
    """PS_2 b and c, BE_1 e and f: right. BE_2 a and d: refused by the vote, then joined image by image, 32 m off."""
    S, r = sr._judge(np.eye(4), rec(share, method), sr.Opts(min_share=auto_place.MIN_SHARE, min_spread=0.25))
    assert (S is not None) == ok == r["applied"]
    assert ok or "of the matches agree" in r["reason"]


def test_with_few_points_the_share_says_nothing():
    few = rec(0.3, None)
    few["rigid"]["votes"] = sr.RIGID_VOTES - 1
    o = sr.Opts(min_share=0.6, min_spread=0.25)
    assert sr._judge(np.eye(4), few, o)[0] is not None and sr.low_share({"reason": "no matches"}, o) is None


@pytest.mark.parametrize("share, warned", [(0.55, True), (0.66, True), (0.74, False)])
def test_a_join_few_matches_agree_on_is_warned_about(monkeypatch, tmp_path, share, warned):
    """E2_3 c and g: two stairwells that look the same, 103 m apart, 66%."""
    seen = []

    def align(exe, a, b, MA, MB, work, opts, *args, **k):
        seen.append(opts.min_share)
        S, r = sr._judge(shift(1), {**rec(share), "ref": a.name}, opts)
        return S, {**r, "registered_b": 19}
    import test_place_pieces as tp
    monkeypatch.setattr(tp, "fake_align", lambda join, calls: align)
    out, _, logs, _ = run(monkeypatch, tmp_path, ["a", "b"], {})
    assert out["b"]["source"] == "auto_images" and set(seen) == {auto_place.MIN_SHARE}
    assert ("warning" in out["b"]) == warned == any("WARNING" in x for x in logs)
    assert not warned or f"only {share:.0%}" in out["b"]["warning"] and "joined to a" in out["b"]["warning"]
    assert "warning" not in out["a"]
