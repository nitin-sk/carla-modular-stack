"""Light logic for B4 (Phase 4 step 7, D-053). Written before the code.

A stop is entered at once and released only after `release_s` of uninterrupted "go"; "none" while the map shows
a route light means unknown: hold the last state. A new light (or no light) starts fresh.
"""

from perception.light_logic import LightSmoother, smooth_sequence


def _run(sm, seq, dt=0.5, lid=7):
    return [sm.step(lid, p, k * dt) for k, p in enumerate(seq)]


def test_stop_is_entered_immediately():
    assert _run(LightSmoother(release_s=1.0), ["go", "stop"]) == ["go", "stop"]


def test_stop_is_released_only_after_release_s_of_go():
    out = _run(LightSmoother(release_s=1.0), ["stop", "go", "go", "go", "go"])
    assert out == ["stop", "stop", "stop", "go", "go"]  # go at t 0.5, 1.0, 1.5: released once 1.0 s of go


def test_a_stop_frame_restarts_the_release_count():
    out = _run(LightSmoother(release_s=1.0), ["stop", "go", "go", "stop", "go", "go", "go"])
    assert out == ["stop", "stop", "stop", "stop", "stop", "stop", "go"]


def test_none_with_a_map_light_holds_the_last_state():
    assert _run(LightSmoother(release_s=1.0), ["stop", "none", "none"]) == ["stop", "stop", "stop"]
    assert _run(LightSmoother(release_s=1.0), ["go", "none"]) == ["go", "go"]


def test_unknown_at_a_new_light_is_treated_as_go():
    """No stop line until the classifier has seen the light (far lights are often 'none' at 40-60 m)."""
    assert _run(LightSmoother(release_s=1.0), ["none", "stop"]) == ["go", "stop"]


def test_a_new_light_or_no_light_resets():
    sm = LightSmoother(release_s=5.0)
    assert sm.step(1, "stop", 0.0) == "stop"
    assert sm.step(None, "none", 0.5) == "go"  # no route light: nothing to stop for
    assert sm.step(2, "go", 1.0) == "go"  # another light: its own state, not light 1's stop
    sm.step(2, "stop", 1.5)
    assert sm.step(3, "go", 2.0) == "go"


def test_release_zero_is_the_raw_classifier_except_none():
    assert _run(LightSmoother(release_s=0.0), ["stop", "go", "none", "stop"]) == ["stop", "go", "go", "stop"]


def test_smooth_sequence_matches_step_by_step():
    lids, preds, ts = [1, 1, 1, None, 2], ["stop", "go", "go", "none", "go"], [0.0, 0.5, 1.0, 1.5, 2.0]
    sm = LightSmoother(release_s=0.5)
    assert smooth_sequence(lids, preds, ts, release_s=0.5) == [sm.step(a, b, c) for a, b, c in zip(lids, preds, ts)]
