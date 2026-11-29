"""perception/eval_learned.py light metrics (D-052): restricted to frames with a route light within 60 m."""

import math

import numpy as np

from perception.eval_learned import light_route_metrics


def test_light_route_metrics_split_dangerous_and_costly_errors_by_band():
    inf = math.inf
    cls = np.array([0, 0, 0, 0, 1, 1, 2, 2])  # stop, stop, stop, stop, go, go, none(off light), none(no light)
    dist = np.array([10, 15, 50, 55, 30, 30, 12, inf])
    pred = np.array([0, 1, 2, 0, 0, 1, 2, 0])
    m = light_route_metrics(cls, dist, pred, bands=((0, 20), (20, 40), (40, 61)))
    assert m["n_route_light_frames"] == 7  # the no-light frame is excluded
    assert m["accuracy_by_band"]["stop 0-20 m"] == (1, 2) and m["accuracy_by_band"]["stop 40-60 m"] == (1, 2)
    assert m["accuracy_by_band"]["go 20-40 m"] == (1, 2)
    assert m["dangerous_stop_to_go_or_none"] == (2, 4)  # (errors, true stop frames)
    assert m["costly_go_to_stop"] == (1, 2)
