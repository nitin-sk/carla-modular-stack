"""Temporal light logic for B4 (Phase 4 step 7, D-053).

The classifier's per-frame errors are asymmetric in cost: missing a red (stop -> go) runs a red light, a false
red (go -> stop) costs a few seconds. So the logic is asymmetric too:
  - a "stop" is entered at once;
  - it is released only after `release_s` of uninterrupted "go" (a stop frame restarts the count);
  - "none" while the map says a route light is there means "can't see it": hold the last state;
  - at a new light nothing is held yet: unknown counts as go (no stop line drawn), because far lights (40-60 m)
    are often unreadable and the car re-decides every tick as it approaches.
Defined in seconds, not frames, so N chosen on the 2 Hz offline sequences carries over to the 20 Hz stack:
release after N consecutive go frames at 2 Hz  <=>  release_s = (N - 1) * 0.5 s.
"""

from __future__ import annotations

import math


class LightSmoother:
    def __init__(self, release_s: float):
        self.release_s = release_s
        self.light = None
        self.state = "go"
        self._go_since = math.inf  # time of the first go frame of the current uninterrupted go run

    def step(self, light_id, pred: str, t: float) -> str:
        """light_id: the map's route light ahead (None = none within range); pred: "stop" | "go" | "none"."""
        if light_id is None or light_id != self.light:
            self.light, self.state, self._go_since = light_id, "go", math.inf
            if light_id is None:
                return "go"
        if pred == "stop":
            self.state, self._go_since = "stop", math.inf
        elif pred == "go":
            if self._go_since == math.inf:
                self._go_since = t
            if self.state == "stop" and t - self._go_since >= self.release_s - 1e-9:
                self.state = "go"
        return self.state


def smooth_sequence(light_ids, preds, ts, release_s: float) -> list[str]:
    sm = LightSmoother(release_s)
    return [sm.step(a, b, c) for a, b, c in zip(light_ids, preds, ts)]
