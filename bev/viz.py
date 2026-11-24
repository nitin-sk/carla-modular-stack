"""BEV visualiser: channels + candidate trajectories → image / video ("visual debugging"; demo source).

Colours (BGR, drawn in this order so later layers stay visible):
  drivable dark grey · lane lines light grey · route blue band · vehicles orange · pedestrians magenta ·
  red-light stop lines red · stop-sign lines yellow · ego white box.
Trajectories (world xy, drawn on top): rejected (collision/infeasible) dim red, feasible grey, chosen green.
Images are upscaled (nearest) so one cell stays a crisp square.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bev.rasterize import GridSpec, box_corners, world_to_grid

COLOURS = {  # BGR
    "drivable": (60, 60, 60), "lane_lines": (170, 170, 170), "route": (150, 90, 30),
    "vehicles": (0, 140, 255), "pedestrians": (200, 0, 200), "tl_stop": (0, 0, 230), "stop_sign": (0, 220, 230),
}
TRAJ_COLOURS = {"rejected": (40, 40, 140), "feasible": (120, 120, 120), "chosen": (0, 220, 0)}


def render(grid: np.ndarray, channels: tuple[str, ...], spec: GridSpec, scale: int = 4,
           ego_half_extent: tuple[float, float] = (2.45, 1.05), trajectories: list[tuple[str, np.ndarray]] = (),
           ego_pose: tuple[float, float, float] | None = None, text: str = "") -> np.ndarray:
    """(C, H, W) grid → BGR image (H*scale, W*scale). `trajectories`: [(kind, (N, 2) world xy)], needs `ego_pose`."""
    img = np.zeros((spec.height, spec.width, 3), np.uint8)
    for name, colour in COLOURS.items():
        if name in channels:
            img[grid[channels.index(name)] > 0.5] = colour
    img = cv2.resize(img, (spec.width * scale, spec.height * scale), interpolation=cv2.INTER_NEAREST)

    def to_px(rc: np.ndarray) -> np.ndarray:
        return np.round(rc[:, ::-1] * scale).astype(np.int32)  # (row, col) → (x, y) pixels

    if ego_pose is not None:
        ex, ey, eyaw = ego_pose
        for kind in ("rejected", "feasible", "chosen"):
            pts = [to_px(world_to_grid(xy, ex, ey, eyaw, spec)) for k, xy in trajectories if k == kind and len(xy) > 1]
            cv2.polylines(img, pts, False, TRAJ_COLOURS[kind], 2 if kind == "chosen" else 1, cv2.LINE_AA)
    # ego box (ego frame: at the grid origin facing up)
    hl, hw = ego_half_extent
    box = box_corners(0.0, 0.0, 0.0, hl, hw)
    cv2.polylines(img, [to_px(world_to_grid(box, 0.0, 0.0, 0.0, spec))], True, (255, 255, 255), 1, cv2.LINE_AA)
    if text:
        for i, line in enumerate(text.splitlines()):
            cv2.putText(img, line, (4, 14 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class VideoWriter:
    """MP4 writer at the simulation rate (20 Hz) unless told otherwise."""

    def __init__(self, path: str | Path, fps: float = 20.0):
        self.path, self.fps, self._w = Path(path), fps, None

    def write(self, img: np.ndarray) -> None:
        if self._w is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = img.shape[:2]
            self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._w.write(img)

    def close(self) -> None:
        if self._w is not None:
            self._w.release()
            self._w = None
