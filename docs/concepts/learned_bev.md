# Learned BEV (Phase 4, B4)

## Intuition
The oracle BEV is a map drawn by someone who can see through walls: the simulator tells us exactly where every car
and pedestrian is. The learned BEV has to draw the same map from what the car's own sensors give it. We keep the
**same page layout** (8 channels, 0.5 m cells, 160 × 96 cells, ego near the bottom, facing up), so the planner and
safety layer can't tell which artist drew it. Any change in driving between B3 and B4 is then caused by perception
alone.

Analogy: a weather map drawn from satellite photos vs one drawn from a few rain gauges. Same legend, different
reliability, and the reliability differs by region (near vs far, open road vs behind a truck).

## What is learned and what is not (D-051 revision)
| channel / output | source in B4 |
|---|---|
| vehicles, pedestrians (cells) | LiDAR → pillars → U-Net (`ped_b`), threshold 0.5 |
| objects (boxes + velocity + predicted paths) | grid → connected components → PCA boxes → CV Kalman tracker → lane-following paths |
| traffic-light stop line | **map** picks the light on our route (≤ 60 m); **camera** classifies its state; smoother |
| drivable, lane lines, same_direction, stop signs, route | HD map (privileged, labelled) |
| static props (cones, warning signs) | **not learned**: never a training target |

## The math
**Pillars.** For each cell *c*, with points *P_c* (ego frame, *z* above ground):
`log_count = log(1 + |P_c|)`, the same for ground (*z* < 0.2), low (0.2–1), mid (1–2) and high (2–4 m) bands,
`max_z`, and `mean_intensity`: 7 features. Log, because point density falls with range²: a car at 5 m gives
~3,000 points, at 40 m ~15.

**U-Net output.** Per cell, per class *k*: `p_k = σ(f_θ(x)_k)`. The head bias is −4, so σ(−4) ≈ 0.018 matches the
~2 % of cells that are objects (a sensible starting prior). The loss is per-pixel BCE (+ class weighting, D-052).

**IoU (per channel).** `IoU = Σ|pred ∩ true| / Σ|pred ∪ true|`, summed over cells and frames (not averaged
per frame, so empty frames don't count as perfect).

**Tracker (CV Kalman, D-053).** State `[x, y, vx, vy]`, constant velocity, `σ_z = 0.5 m` measurement noise. Velocity
starts at 0 and is only reported after 3 hits, because a fresh track's velocity is noise. The cost: a car seen for
the first time is "static" for 3 ticks (0.15 s at 20 Hz).

**Light smoother.** Stop → go only after 0.5 s of consecutive "go" (N = 2 at the 2 Hz label rate); go → stop at once.
Asymmetric because running a red is worse than a late start.

## Worked example
A parked car 30 m ahead in the next lane: about 40 LiDAR points, spread over 10 × 4 cells. Pillars give low/mid
counts of 1–3 per cell. The U-Net outputs p ≈ 0.8 on 30 cells, and 30 cells → 1 blob → PCA box 4.5 × 2.0 m (after
the −0.17 / −0.15 m size-bias correction). The tracker matches it to the same track every tick. The CA tracker
(smoke 1) let the blob-centre jitter of ±0.2 m read as 0.5–1 m/s of motion, so 28 % of parked cars "moved". The CV
tracker with σ_z 0.5 cut that to 1.9 %.

```
LiDAR (2 half sweeps) ─► pillars (7×160×96) ─► U-Net ─► p(veh), p(ped) ─► threshold ─► blobs ─► boxes
                                                                                           │
camera (narrow) ─► light net ─► smoother ─► stop line?         HD map ─► lanes, route      ▼
                                      └────────────► 8-channel BEV + objects ◄──── tracker + lane paths
```

## How it maps to our code
- `bev/learned.py`: `LearnedBEV.get()` (the provider), `B4_TRACKER`, `LearnedBEVConfig`
- `perception/pillars.py`: `pillar_features`; `perception/model.py`: `PillarUNet`, `LightNet`
- `perception/detect.py`: `detections_from_grid`, `attach_paths`, `SIZE_BIAS_M`
- `perception/light_logic.py`: `LightSmoother`; `planning/tracking.py`: `MultiObjectTracker`
- `bev/compare.py`: `compare_to_oracle` (logging only: online IoU, ghost check)
- `eval/failure_analysis.py`, `eval/iou_vs_score.py`: steps 10 and research question 3

## Common pitfalls (ones we hit)
- **Replay rate hides tracker behaviour.** At 2 Hz the 3-hit gate is 1.5 s; at 20 Hz it's 0.15 s. Jitter only showed
  up in a 20 Hz replay (D-053).
- **Accelerations from a tracker are noisy.** The CA model turned box-centre jitter into phantom hard braking of the
  lead (17 % of lead ticks below −3.5 m/s²). Fixing that with CV lost most braking-lead coverage (D-054).
- **Untrained classes don't exist.** 15 of the 29 held-out collisions were construction props. IoU didn't warn us,
  because the props are a tiny part of the vehicle channel.
- **Seeing isn't predicting.** Side cars stayed in the BEV (IoU 0.6–0.9 before impact), but slow or late velocities
  meant the merge_side check rarely fired. Active override time fell 87 % vs B3. Likely mechanism (inferred): B4 crept
  into the merge zone where B3 held earlier, and the side car moved into a slow or stopped ego.
- **Test data leakage.** The first light models had seen the selection split; they were retrained (`--select`) before
  choosing N.
- **Driving Score can hide a safety regression.** Held-out DS was equal (+1.0 [−1.7, +3.9]), but collisions/km tripled.

## Explain it in 60 seconds
"B4 swaps the simulator's ground-truth bird's-eye view for one predicted from LiDAR. Points go into 0.5 m pillars,
a small U-Net segments vehicles and pedestrians, connected components become boxes, and a constant-velocity Kalman
filter gives them velocities. Traffic lights are located from the map and read by a camera classifier with an
asymmetric smoother. The output has exactly the same format as the oracle, so the planner doesn't change. On 200
held-out routes, driving score was unchanged, but collisions per km went from 0.75 to 2.3. Half of those were
construction props we never trained on; most of the rest were side cars the model saw but didn't predict would
merge, so it crept into the merge zone where the oracle stack held back. And there was no detectable per-route
relationship between IoU and the score change (Spearman 0.11, one seed, noisy ΔDS), which is the case for evaluating
closed-loop instead of trusting offline metrics."
