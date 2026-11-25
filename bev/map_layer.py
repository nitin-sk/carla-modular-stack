"""Static map layers of the oracle BEV: drivable area and lane lines, from the CARLA map (docs/concepts/bev.md).

Built once per town at agent setup (Town12 offline: map 0.9 s, 335 k driving waypoints at 2 m in 0.1 s), then
rendered per tick around the ego:

  - every driving-lane waypoint w and its successor w.next(step) become one quad, half a lane width either side
    of the centre line (drivable channel);
  - the left/right lane boundaries of the same segments become thin line quads (lane_lines channel), skipped
    inside junctions (overlapping turn lanes would paint the whole junction);
  - per tick, only segments within the grid's radius are drawn (KD-tree over segment midpoints).

Drawing uses OpenCV on a 4× supersampled canvas averaged back down with a 0.5 threshold: OpenCV's fillPoly includes
both boundary rows/columns (≈ one cell too big at native resolution); at 4× that error is a quarter cell (0.125 m),
and it stays in C (hundreds of quads per tick). Actor boxes, where exact size matters most, use
rasterize.fill_convex (exact cell-centre rule) instead.

Map queries keep the real z (D-014: Town12 roads at z ≈ 340 m).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from bev.rasterize import GridSpec

SS = 4  # supersampling factor
LINE_WIDTH_M = 0.3


@dataclass
class MapSegments:
    quads: np.ndarray  # (N, 4, 2) drivable quads, world xy
    left: np.ndarray  # (N, 2, 2) left boundary segment, world xy
    right: np.ndarray  # (N, 2, 2) right boundary segment
    in_junction: np.ndarray  # (N,) bool
    mid: np.ndarray  # (N, 2) segment midpoints (culling)
    junction_hulls: list[np.ndarray]  # convex hull (K, 2) of all lane quads of each junction, world xy
    junction_mid: np.ndarray  # (J, 2) hull centroids (culling)
    yaw: np.ndarray  # (N,) lane travel direction of each segment [rad] (for the same_direction channel)


def build_segments(carla_map, step: float = 2.0) -> MapSegments:
    """Walk every driving lane in `step` m pieces (needs only a carla.Map; works offline from OpenDRIVE)."""
    quads, left, right, junc, mid, yaw = [], [], [], [], [], []
    jpts: dict[int, list] = {}
    for w in carla_map.generate_waypoints(step):
        for n in w.next(step):
            a, b = w.transform, n.transform
            pa, pb = np.array([a.location.x, a.location.y]), np.array([b.location.x, b.location.y])
            # each end uses its own heading, so quads follow curves without gaps
            ra = _right(a.rotation.yaw)
            rb = _right(b.rotation.yaw)
            ha, hb = w.lane_width / 2.0, n.lane_width / 2.0
            la, lb = pa - ra * ha, pb - rb * hb
            rra, rrb = pa + ra * ha, pb + rb * hb
            quads.append([la, lb, rrb, rra])
            left.append([la, lb])
            right.append([rra, rrb])
            junc.append(w.is_junction or n.is_junction)
            mid.append((pa + pb) / 2.0)
            yaw.append(float(np.arctan2(pb[1] - pa[1], pb[0] - pa[0])) if np.hypot(*(pb - pa)) > 1e-3
                       else float(np.radians(a.rotation.yaw)))
            for wp in (w, n):
                if wp.is_junction:
                    jpts.setdefault(wp.junction_id, []).extend(quads[-1])
    # Junction interiors: CARLA only defines the turning lanes, so the tarmac between them would look
    # non-drivable. Fill each junction with the convex hull of its lane quads instead.
    hulls = [_hull(np.array(v)) for v in jpts.values()]
    jmid = np.array([h.mean(axis=0) for h in hulls]) if hulls else np.zeros((0, 2))
    return MapSegments(np.array(quads), np.array(left), np.array(right), np.array(junc), np.array(mid), hulls, jmid,
                       np.array(yaw))


def _hull(pts: np.ndarray) -> np.ndarray:
    return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)


def _right(yaw_deg: float) -> np.ndarray:
    """Unit vector pointing to the RIGHT of heading yaw in CARLA's left-handed frame: (−sin ψ, cos ψ)."""
    y = np.radians(yaw_deg)
    return np.array([-np.sin(y), np.cos(y)])


TILE_M = 64.0  # world tile size [m]
TILE_RES = 0.125  # world raster resolution [m/px] = grid res / SS
TILE_PX = round(TILE_M / TILE_RES)  # 512
# lane-heading tile codes: 0 = no lane, 1..254 = travel direction quantised to 360/253 ≈ 1.4°, 255 = junction
# (no "oncoming" side inside a junction)
HEAD_JUNCTION = 255
HEADING_WARP_FLAGS = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP  # never interpolate codes (see render)


def heading_code(yaw: float) -> int:
    return 1 + round((yaw % (2 * np.pi)) / (2 * np.pi) * 253) % 254


class MapLayer:
    """Static map layers rendered ONCE into world-aligned tiles (64 m, 0.125 m/px, lazily, cached), then warped
    into the ego grid every tick with one cv2.warpAffine (nearest) on the SS× canvas + the same coverage rule.
    Why: drawing the hundreds of lane quads around the ego every tick cost 12–26 ms; the map never changes."""

    def __init__(self, segs: MapSegments, spec: GridSpec):
        assert abs(spec.res / SS - TILE_RES) < 1e-9, "tile resolution must equal the supersampled grid resolution"
        self.segs, self.spec = segs, spec
        self.tree = cKDTree(segs.mid)
        self.jtree = cKDTree(segs.junction_mid) if len(segs.junction_mid) else None
        self.lq = _line_quads(np.concatenate([segs.left, segs.right]), LINE_WIDTH_M)
        self.lq_junc = np.concatenate([segs.in_junction, segs.in_junction])
        self.ltree = cKDTree(self.lq.mean(axis=1))
        self._tiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ---- tiles ------------------------------------------------------------------------------------------------
    def _tile(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (i, j) not in self._tiles:
            x0, y0 = i * TILE_M, j * TILE_M
            centre, r = [x0 + TILE_M / 2, y0 + TILE_M / 2], TILE_M * 0.75 + 10.0
            drv = np.zeros((TILE_PX, TILE_PX), np.uint8)
            lanes = np.zeros((TILE_PX, TILE_PX), np.uint8)
            seg_idx = self.tree.query_ball_point(centre, r)
            polys = [self.segs.quads[k] for k in seg_idx]
            hulls = [self.segs.junction_hulls[k] for k in self.jtree.query_ball_point(centre, r + 80.0)] if self.jtree else []
            _fill_world(drv, polys + hulls, x0, y0)
            _fill_world(lanes, [self.lq[k] for k in self.ltree.query_ball_point(centre, r) if not self.lq_junc[k]], x0, y0)
            # lane heading per pixel: junctions first (code 255), then each lane quad with its direction code
            head = np.zeros((TILE_PX, TILE_PX), np.uint8)
            _fill_world(head, hulls + [self.segs.quads[k] for k in seg_idx if self.segs.in_junction[k]], x0, y0,
                        HEAD_JUNCTION)
            for k in seg_idx:
                if not self.segs.in_junction[k]:
                    _fill_world(head, [self.segs.quads[k]], x0, y0, heading_code(self.segs.yaw[k]))
            self._tiles[(i, j)] = (drv, lanes, head)
        return self._tiles[(i, j)]

    # ---- per tick ---------------------------------------------------------------------------------------------
    def render(self, ego_x: float, ego_y: float, ego_yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(drivable, lane_lines, same_direction) channels, each (H, W) float32 in {0, 1}.
        same_direction: lanes whose travel direction is within ±90° of the ego's heading, plus junction interiors."""
        sp = self.spec
        R = sp.radius_m + 1.0
        i0, i1 = int(np.floor((ego_x - R) / TILE_M)), int(np.floor((ego_x + R) / TILE_M))
        j0, j1 = int(np.floor((ego_y - R) / TILE_M)), int(np.floor((ego_y + R) / TILE_M))
        ni, nj = i1 - i0 + 1, j1 - j0 + 1
        mos_d = np.zeros((nj * TILE_PX, ni * TILE_PX), np.uint8)  # rows = y, cols = x
        mos_l = np.zeros_like(mos_d)
        mos_h = np.zeros_like(mos_d)
        for a in range(ni):
            for b in range(nj):
                d, l_, h = self._tile(i0 + a, j0 + b)
                sl = (slice(b * TILE_PX, (b + 1) * TILE_PX), slice(a * TILE_PX, (a + 1) * TILE_PX))
                mos_d[sl], mos_l[sl], mos_h[sl] = d, l_, h
        M = self._dst_to_src(ego_x, ego_y, ego_yaw, i0 * TILE_M, j0 * TILE_M)
        size = (sp.width * SS, sp.height * SS)
        flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        cd = cv2.warpAffine(mos_d, M, size, flags=flags, borderValue=0)
        cl = cv2.warpAffine(mos_l, M, size, flags=flags, borderValue=0)
        # Heading CODES must never be interpolated: blending code 1 (≈0°) with 254 (≈359°) gives ≈127 (180°) and
        # would mark the ego's own lane as oncoming; blending with 0 (no lane) or 255 (junction) is just as wrong.
        # Its own explicit nearest-neighbour flag, so a change to the other layers can't leak into it.
        ch = cv2.warpAffine(mos_h, M, size, flags=HEADING_WARP_FLAGS, borderValue=0)
        # same direction ⇔ cos(lane yaw − ego yaw) > 0, decided per sub-pixel via a 256-entry lookup table
        lut = np.zeros(256, np.uint8)
        codes = np.arange(1, 255)
        lut[codes] = np.where(np.cos((codes - 1) / 253 * 2 * np.pi - ego_yaw) > 0, 255, 0)
        lut[HEAD_JUNCTION] = 255
        return _cover(cd, sp, 0.5), _cover(cl, sp, 1e-6), _cover(lut[ch], sp, 0.5)

    def _dst_to_src(self, ex: float, ey: float, eyaw: float, x0: float, y0: float) -> np.ndarray:
        """2×3 affine: supersampled ego-canvas pixel (x_o = col, y_o = row) → mosaic pixel (u = x, v = y).
        canvas px centre → grid (row, col) = ((y_o + .5)/SS, (x_o + .5)/SS) → ego (f, r) → world → mosaic px."""
        sp = self.spec
        c, s = np.cos(eyaw), np.sin(eyaw)
        # f = (ego_row - row) * res ; r = (col - ego_col) * res ; row = (y_o + .5)/SS ; col = (x_o + .5)/SS
        # world x = ex + c f - s r ; world y = ey + s f + c r   (inverse of rasterize.world_to_ego)
        # mosaic u = (x - x0)/TILE_RES - .5 ; v = (y - y0)/TILE_RES - .5
        k = sp.res / SS  # metres per canvas px
        # f = a_f + b_f * y_o, r = a_r + b_r * x_o
        a_f, b_f = (sp.ego_row - 0.5 / SS) * sp.res, -k
        a_r, b_r = (0.5 / SS - sp.ego_col) * sp.res, k
        # x = ex + c(a_f + b_f y_o) - s(a_r + b_r x_o)
        mx = np.array([-s * b_r, c * b_f, ex + c * a_f - s * a_r - x0])
        my = np.array([c * b_r, s * b_f, ey + s * a_f + c * a_r - y0])
        return np.stack([mx / TILE_RES + np.array([0, 0, -0.5]), my / TILE_RES + np.array([0, 0, -0.5])])


def _fill_world(img: np.ndarray, polys: list[np.ndarray], x0: float, y0: float, value: int = 255) -> None:
    """Draw world polygons into a tile image (rows = y, cols = x), one convex fill each (see _cover)."""
    for p in polys:
        uv = (np.asarray(p, float) - (x0, y0)) / TILE_RES - 0.5
        cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), int(value), lineType=cv2.LINE_8, shift=4)


def _cover(canvas: np.ndarray, sp: GridSpec, min_cover: float) -> np.ndarray:
    """SS× canvas → grid cell set iff at least `min_cover` of its SS² sub-pixels are set.
    Drivable uses 0.5 (majority); lane lines use any coverage (a 0.3 m line straddling two 0.5 m cells covers
    < 50 % of each and vanished under the majority rule)."""
    cover = canvas.reshape(sp.height, SS, sp.width, SS).mean(axis=(1, 3)) / 255.0
    return (cover >= min_cover).astype(np.float32)


def _line_quads(segs: np.ndarray, width_m: float) -> np.ndarray:
    """(N, 2, 2) segments → (N, 4, 2) thin rectangles."""
    if len(segs) == 0:
        return np.zeros((0, 4, 2))
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    n = np.linalg.norm(d, axis=1, keepdims=True)
    n[n < 1e-9] = 1.0
    perp = np.stack([-d[:, 1], d[:, 0]], axis=1) / n * (width_m / 2.0)
    return np.stack([a + perp, b + perp, b - perp, a - perp], axis=1)
