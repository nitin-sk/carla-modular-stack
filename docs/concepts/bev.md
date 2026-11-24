# Bird's-eye-view (BEV) grid

## Intuition
A BEV grid is a top-down "map you could print": each cell answers a few yes/no questions ("is this road? is a car
here? is there a red-light stop line here?"). Each question gets its own channel. Downstream modules stop caring
*where the information came from* (simulator truth now, a LiDAR network in Phase 4). That is the whole point of the
oracle → learned swap: same grid, different provider, so any change in driving score is caused by perception.

## Our grid (D-024)
```
            64 m ahead
   ┌──────────────────────────┐ row 0
   │                          │
   │          ▲ ego           │ row 128  (ego bbox centre, facing up)
   │                          │
   └──────────────────────────┘ row 160 (16 m behind)
   col 0      col 48       col 96      0.5 m/cell → 160 × 96 cells = 80 m × 48 m
```
- **0.5 m/cell:** a lane (2.75–3.5 m) is 5–7 cells wide, a car about 9 × 4, a pedestrian 1–2 cells. Finer grids
  quadruple the cost per halving for the learned model; coarser ones make pedestrians vanish.
- **64 m ahead:** braking from 20 m/s (72 km/h) at 4 m/s² takes 50 m; the lattice horizon (≤ 5 s at ≤ 13.9 m/s ≈ 70 m)
  roughly matches. **16 m behind:** enough to see a car approaching in the next lane before a lane change.
- **±24 m sideways:** a junction's cross traffic is visible about 2–3 s before it arrives.

## Channels (D-026/D-030: 8 instead of the default 6)
| # | name | from (oracle) | why |
|---|---|---|---|
| 0 | drivable | driving lanes + junction interiors (map) | road bounds for the planner |
| 1 | lane_lines | lane boundaries outside junctions | lane keeping / lane-change cost |
| 2 | route | the global route, 1 m band | which way to go at junctions |
| 3 | vehicles | vehicles + spawned static props (boxes) | collision checks |
| 4 | pedestrians | walkers + bicycles (≥ 1 × 1 m) | collision checks, extra margin |
| 5 | tl_stop | stop lines of red/yellow lights | stay stopped |
| 6 | stop_sign | stop lines of stop signs | stop, then go |
| 7 | same_direction | lanes heading within ±90° of the ego + junctions (map) | cost for using oncoming lanes |

Red lights and stop signs both produce a stop line but mean different things. In one channel, neither the planner
nor a learned model could tell "wait for green" from "stop, then proceed", so we split them.

Velocities are not in the grid: the oracle also returns `BEV.objects` (a Track per actor with position, size, yaw,
velocity) for constant-velocity prediction. In Phase 3 a tracker produces the same list from the grid, so the
planner never changes (Nitin's choice, D-024).

## The math: world → grid
CARLA's frame is **left-handed** (x east, **y south = right**, yaw clockwise seen from above). For an ego at
(x_e, y_e) with yaw ψ and a world point (x, y), with d = (x − x_e, y − y_e):

    forward f =  cos ψ · d_x + sin ψ · d_y
    right   r = −sin ψ · d_x + cos ψ · d_y
    row = ego_row − f / res        col = W/2 + r / res

**Worked example:** ego at (100, −50) facing +y (ψ = +90°, i.e. "south" in CARLA). A car at (90, −40): d = (−10, 10)
→ f = 0·(−10) + 1·10 = 10 m ahead, r = −1·(−10) + 0·10 = **+10 m right**
→ row 128 − 20 = 108, col 48 + 20 = 68. In a right-handed frame you'd have put it on the left; that's the pitfall
`tests/test_rasterize.py` guards in every direction.

## How it maps to our code
- `bev/rasterize.py`: `GridSpec`, `world_to_ego`, `world_to_grid`, `box_corners`, `fill_convex` (exact cell-centre rule)
- `bev/map_layer.py`: `build_segments` (lane quads, lines, junction hulls from the CARLA map), `MapLayer.render`
  (world tiles cached once, warped into the ego grid every tick)
- `bev/oracle.py`: `OracleBEV.get` (map layers + route + actor boxes + stop lines, and `objects`)
- `bev/viz.py`: `render`, `VideoWriter`

## Common pitfalls (the ones we actually hit)
1. **OpenCV fills one cell too many.** `cv2.fillPoly` paints the boundary row/column on *both* sides: a 4 × 2 m car
   became 4.5 × 2.5 m at 0.5 m/cell. Actor boxes use an exact "cell centre inside the polygon" rule instead.
2. **One `fillPoly` call with overlapping polygons leaves holes** (even–odd filling): every lane joint overlaps.
   Each convex polygon is filled on its own.
3. **Thin lines vanish under a majority rule.** A 0.3 m lane line straddling two 0.5 m cells covers < 50 % of
   each. Lane lines use "any coverage", drivable area uses "≥ 50 %".
4. **Junctions only contain turning lanes,** so the tarmac between them looked non-drivable (holes the planner
   would refuse to cross). Each junction is filled with the convex hull of its lanes.
5. **Speed:** drawing hundreds of lane quads every tick took 12–26 ms of the 50 ms budget. The map is static, so
   it's rendered once into 64 m world tiles at 0.125 m/px and warped into the grid (≈ 3 ms per tick, ≤ 1.2 % of
   cells differ from direct drawing, lane lines within one cell).
6. **Hidden actors:** scenarios park actors ~100–500 m below the map before they appear. Anything > 30 m above
   or below the ego is ignored.
7. **Large maps:** always query the map with the real z (Town12 roads sit at z ≈ 340 m; D-014).

## Explain it in 60 seconds
"My planner never sees the simulator directly. It sees an 8-channel bird's-eye grid: drivable road, lane lines, the
route, vehicles, pedestrians, two kinds of stop line and which lanes run my way, at 0.5 m per cell, 64 m ahead and 16 m behind, plus a
list of objects with velocities for prediction. In the oracle version I rasterise it from simulator truth, and later
a LiDAR network produces the same grid. That makes the perception gap measurable as a clean A/B. Most of the work
was getting the geometry exactly right: CARLA's left-handed frame, OpenCV's off-by-one fills, and keeping it at
about 3 ms per tick by pre-rendering the static map into tiles."
