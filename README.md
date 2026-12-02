# carla-modular-stack

A modular self-driving stack in **CARLA 0.9.15**, evaluated closed-loop on **Bench2Drive**. It measures how much
driving is lost when ground-truth ("oracle") perception is replaced by a learned LiDAR + camera model, and which
perception errors cause which failures.

**Headline (200 held-out routes, seed 0):**
- **Perception gap:** swapping oracle perception for learned perception made no detectable Driving Score difference.
  Paired ΔDS B4 − B3 was +1.03, 95 % CI [−1.74, +3.92].
- **The cost is in collisions.** Collisions per km rose from 0.75 to 2.31. Construction props that the model was never
  trained on account for 15 of the 29 collisions (1.11/km without them). Most of the rest involve side cars it saw but
  didn't predict would merge.
- **TensorRT:** running the same networks as TensorRT FP16 engines changed nothing: ΔDS +0.11 [−1.63, +1.84].

> **PRIVILEGED.** Every row of ours uses the exact ego pose, the dense 1 m route and the posted speed limit from the
> simulator (D-008, D-015).
> - **B1–B3** also use the oracle BEV (simulator ground truth).
> - **B4/B5** use a learned BEV from LiDAR + a front camera, plus the HD map from the simulator (map channels, stop
>   lines, lane-following prediction; D-051).
>
> So our rows are **not** sensor-only results and are not directly comparable to the end-to-end baselines below.
> All our numbers use the route file **`bench2drive_0.0.4_val.xml`**.

## Problem

Modular stacks let you swap one module and measure the effect. The research questions:

1. **Oracle baseline:** with perfect perception, how well does a hand-built stack drive?
2. **Perception gap:** how much Driving Score (DS) is lost when the oracle BEV is replaced by a learned one, and which
   errors cause which infractions?
3. **Offline vs closed loop:** does offline perception quality (per-channel IoU) predict the closed-loop drop?

Every run in the experiment matrix changes exactly one thing from the run it is compared with.

## Architecture

```
                        ┌──────────────────── BEVProvider.get(sensors, ego) → BEV (8×160×96, 0.5 m/cell) ─────────────────┐
 CARLA 0.9.15           │  oracle  (B1–B3)  bev/oracle.py      simulator ground truth: map, route, actors, light state    │
 + Bench2Drive ──────►  │  learned (B4)     bev/learned.py     LiDAR → pillars → U-Net (vehicles, pedestrians)            │
 leaderboard            │                                      → detections → CV Kalman tracker; camera → light classifier │
 (20 Hz, sync)          │  learned_trt (B5) bev/learned_trt.py the same, with the networks run as TensorRT FP16 engines   │
                        └────────────────────────────────────────────┬────────────────────────────────────────────────────┘
                                                                     ▼ grid + object list (position, velocity, predicted lane path)
                        Planner.plan        planning/lattice.py     Frenet lattice: lateral quintics × speed quartics,
                                                                     feasibility, space-time collision check, weighted cost
                                                                     ▼ trajectory
                        SafetyLayer.check   planning/safety.py      TTC / conflict check along the plan; may only slow down
                                            (B3–B5)                  (yield, comfort or emergency stop), every override logged
                                                                     ▼ trajectory
                        Controller.step     control/pure_pursuit.py  pure pursuit + PID (B0, B1, B3–B5)
                                            control/mpc.py           linearised bicycle MPC, steering only (B2, side branch)
                                                                     ▼ steer / throttle / brake
```

- **Entry point:** `agent/b2d_agent.py` reads `configs/b<k>.yaml` and wires the four interfaces.
- **Fixed interfaces:** `core/types.py`.
- **B0 (route following only):** no BEV and no planner. It follows the route with pure pursuit + PID.

## Results

**Every number below is recomputed from the finalized run folders by `eval/final_table.py`.** Output:
`results/analysis/final/final_table.{json,md}`. The run folders are:

- `results/b0_dev_v2`, `results/b0_heldout`
- `results/b1_dev_v4`, `results/b1_heldout`
- `results/b2_dev_mpc_only`, `results/b2_heldout`
- `results/b3_dev`, `results/b3_heldout`
- `results/b4_dev`, `results/b4_heldout`
- `results/b5_dev`, `results/b5_heldout`

Each folder is read-only and checksummed (`MANIFEST.sha256`). Its `provenance.txt` records the git commit, config,
CARLA version, driver and Bench2Drive commit.

Two route sets:
- **Held-out:** the 200 routes never used for tuning, seed 0 (the official protocol).
- **Dev:** the 20-route tuning subset (D-012), 3 seeds.

Each "ΔDS vs ref" is a paired per-route difference, with a bootstrap 95 % CI over routes (10,000 resamples).

| Run | What changes | Held-out DS [95 % CI] | ΔDS vs ref [95 % CI] | SR % | RC % | coll/km (excl. props) | red lights | Dev DS (3 seeds, ± std) | Dev coll/km |
|---|---|---|---|---|---|---|---|---|---|
| B0 | route following, pure pursuit + PID | 47.37 [43.6, 51.2] | – | 76.0 | 85.7 | 13.31 (11.77) | 38 | 55.25 ± 2.19 | 9.43 |
| B1 | + oracle BEV + lattice planner | 51.32 [46.7, 55.9] | +3.95 [−0.57, +8.57] vs B0 | 33.5 | 54.7 | 0.90 (0.90) | 11 | 64.64 ± 1.56 | 1.15 |
| B2 | B1 with MPC steering (side branch) | 46.78 [42.5, 51.2] | **−4.54 [−6.79, −2.50]** vs B1 | 29.5 | 51.5 | 1.82 (1.82) | 10 | 57.10 ± 1.95 | 1.28 |
| B3 | B1 + tracker + TTC safety layer | 50.76 [46.2, 55.4] | −0.56 [−1.70, +0.34] vs B1 | 32.5 | 53.9 | 0.75 (0.75) | 10 | 63.88 ± 4.00 | 0.97 |
| B4 | B3 with learned LiDAR BEV + camera lights | 51.78 [47.0, 56.6] | +1.03 [−1.74, +3.92] vs B3 | 34.0 | 56.0 | 2.31 (1.11) | 8 | 56.36 ± 2.12 | 2.46 |
| B5 | B4 with TensorRT FP16 engines | 51.90 [47.1, 56.7] | +0.11 [−1.63, +1.84] vs B4 | 35.5 | 56.5 | 2.13 (1.10) | 10 | 59.34 ± 2.50 | 1.83 |

How to read the table:
- **SR** = success rate (routes completed), **RC** = mean route completion.
- **Collisions/km** counts unique collision infractions per km driven. "Excl. props" leaves out static construction
  props.
- **B2 is a side branch** (D-047). On dev, MPC steering halved tracking error, but it lost DS to close-quarters
  deadlocks (D-046). That loss replicated on held-out. B3 therefore builds on B1, not B2.
- **What B0 → B1 shows:** the planner's gain over route following is mostly safety. Collisions per km fell from 13.3 to
  0.9. Route completion fell too, mostly from blocking (D-050).

![Driving Score by run](docs/img/ds_by_run.png)
![Collisions per km by run](docs/img/collisions_by_run.png)

**Latency next to CARLA.** These are p50 / p95 over all held-out ticks except the first, in ms; the tick budget is
50 ms (D-057).

| | whole tick | BEV | U-Net | planner | safety |
|---|---|---|---|---|---|
| B3 (oracle) | 32.47 / 60.62 | 13.84 / 16.86 | – | 17.96 / 44.61 | 0.67 / 1.09 |
| B4 (PyTorch, bf16) | 31.93 / 53.25 | 18.07 / 27.00 | 1.92 / 3.66 | | |
| B5 (TensorRT FP16) | 30.90 / 52.17 | 16.90 / 25.09 | 0.73 / 3.23 | | |

TensorRT cut the U-Net from 1.92 to 0.73 ms, but the whole tick only from 31.9 to 30.9 ms. Most of the BEV time goes
to the map rasteriser (~9 ms) and to camera preprocessing (JPEG round trips, ~5 ms on ticks with a light in range).
Parity on the held-out town (split C), PyTorch → TensorRT:
- vehicle IoU 0.8082 → 0.8083;
- pedestrian IoU 0.3395 → 0.3395;
- light agreement 99.95 %.

TensorRT also needed one fix: a BatchNorm variance of 1.9e5 overflowed FP16. Folding BatchNorm into the convolutions in
FP32 before the cast fixed it (D-056).

## Failure analysis (B4 vs B3, held-out)

Source: D-055; `eval/failure_analysis.py`; gate checks in `results/scratch/b4_gate_checks/`.

- **Most failures aren't perception.** 130 of B4's 170 held-out failure events also happen in B3. 119 of those are
  stalls: the planner can't pass through the oncoming lane, or deadlocks at close quarters.
- **Construction props (22 routes).** Static traffic-warning props were never a training class. B3 sees them in the
  oracle BEV and stalls in front of them until the tick cap. B4 drives 5–9 RC points further, hits one prop (15 routes)
  and takes the collision penalty. Net effect on DS: **−6.25 [−10.57, −1.41]**. On the other 178 routes ΔDS is **+1.92
  [−1.12, +5.16]**.
- **Side and merging cars (10 collisions).**
  - Whole-grid vehicle IoU stayed 0.61–0.87 in the 2 s before impact, so the cars were mostly in B4's BEV.
  - The merge_side override fired far less: active ticks fell from 8,063 to 1,060. The constant-velocity tracker builds
    up velocity slowly, so a car cutting in looks slower or later than it is.
  - Likely mechanism (inferred): B4 crept into the merge zone where B3 had held earlier.
- **Research question 3.** Per route, online IoU vs ΔDS: vehicles Spearman ρ 0.11 (p 0.12), pedestrians 0.14 (p 0.09).
  **No detectable per-route relationship (one seed, noisy ΔDS).** The failures come from a class the model never learned
  and from velocity errors, which a cell-average IoU barely registers.

![Online IoU vs ΔDS per route](docs/img/iou_vs_ds.png)

## Published baselines

Numbers were copied from the linked sources and checked against them on 2026-12-01; the machine-readable list is
`eval/baselines.json`. Bench2Drive has two different 220-route files (D-016, D-019), and a number from one can't be
compared with a number from the other. Every published number is tagged with its route file.

**Route file `bench2drive_0.0.4_val.xml`, the same file as ours.** Source: Bench2Drive v0.0.4 results,
[docs/v004_update.md](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/docs/v004_update.md), also in the README
"V0.0.4 (Currently in use)" table. These are sensor-based end-to-end policies.

| Method (as printed) | DS | SR % |
|---|---|---|
| LEAD | 95.59 | 87.28 |
| SimLingo | 86.55 | 70.45 |
| Drive-π0 | 69.71 | 45.91 |
| DriveTransformer | 60.20 | 35.91 |
| DriveAdapter | 54.96 | 30.45 |
| ThinkTwice | 52.84 | 27.73 |
| TCP | 51.44 | 26.36 |
| UniAD | 38.69 | 19.09 |
| VAD | 38.65 | 17.27 |
| AD-MLP | 35.39 | 0.00 |
| **ours, PRIVILEGED, all 220 routes, seed 0** | | |
| B1 oracle BEV + lattice | 52.63 | 35.00 |
| B3 + safety layer (oracle upper bound) | 52.08 | 33.64 |
| B4 learned BEV | 52.19 | 35.00 |
| B5 learned BEV, TensorRT | 52.46 | 35.91 |

- **Which rows of ours:** these are all 220 routes at seed 0, so the set matches the published numbers. It includes the
  20 dev routes used for tuning. The held-out table above is the honest number.
- **TCP:** the 51.44 is the row printed as plain "TCP" on this route file. The 40.70 often quoted for TCP is a different
  variant on the other route file (next table).

**Route file `bench2drive220.xml`, the original 220 routes. Not comparable to our rows.** These papers predate the v0.0.4
file and say only "220 routes", so they are on the original file (evidence rule in D-019).

| Method (as printed) | DS | SR % | Source |
|---|---|---|---|
| PDM-Lite (rule-based expert, **privileged**) | 97.02 | 92.27 | [Zimmerlin et al. 2024, arXiv 2412.09602](https://arxiv.org/abs/2412.09602), Table 4 |
| TFv6 (LEAD paper, best) | 95.2 | 86.8 | [Nguyen et al., arXiv 2512.20563](https://arxiv.org/abs/2512.20563), mean of 3 training seeds |
| SimLingo | 85.07 | 67.27 | [Renz et al. 2025, arXiv 2503.09594](https://arxiv.org/abs/2503.09594), Table 2 (± 0.95 DS) |
| TF++ (TransFuser++) | 84.21 | 67.27 | arXiv 2412.09602, Table 4 (trained on PDM-Lite data) |
| TCP-traj* | 59.90 | 30.00 | [Bench2Drive paper, arXiv 2406.03877](https://arxiv.org/abs/2406.03877), Table 3 |
| TCP* | 40.70 | 15.00 | arXiv 2406.03877, Table 3 (* = expert feature distillation) |

- **The same methods score differently on the two files:** SimLingo 85.07 here vs 86.55 on v0.0.4; TCP* 40.70 here vs
  TCP 51.44 on v0.0.4. That's why the two tables are kept apart.
- **PDM-Lite** is a privileged rule-based expert, like our oracle rows. It shows how far a privileged planner can go on
  this benchmark: our oracle stack scores well below it.

## Limitations

- **Privileged inputs everywhere** (exact pose, dense route, speed limit; the HD map in B4/B5). B4 is not a sensor-only
  result.
- **Planner limits cost the most DS.** There's no overtaking through the oncoming lane, and the car deadlocks in close
  quarters (D-046, D-050). These stalls are about 95 % of B1's lost DS and dominate every row from B1 on.
- **One seed on held-out.** The CIs cover route-to-route variation, not seed noise. Dev runs 3 seeds, but its 20 routes
  were used for tuning, so it's optimistic for the tuned stacks.
- **The learned BEV has no props class,** and the constant-velocity tracker builds up velocity slowly.
- **The safety layer only slows down,** so it can't avoid being rear-ended after a merge (route 36792).

## What's next

1. **Overtaking through the oncoming lane:** a gap-checked lattice branch for *TwoWays obstacles (11 held-out *TwoWays routes
   are blocked today, D-050).
2. **Deadlock escape:** a reverse or creep primitive when no candidate is feasible next to a stationary vehicle.
3. **A props class in the learned BEV:** label construction cones and warnings in the dataset, which should remove most
   of B4's extra collisions.
4. **An end-to-end baseline on the same route file and seeds,** for example TCP or TF++ from their released checkpoints.
   It would give a like-for-like comparison against our modular stack.
5. Smaller items:
   - a GNSS/IMU localisation run ("B4-loc", D-015);
   - a faster map rasteriser, the real latency target (D-057).

## How to set up and reproduce a run

Tested on Ubuntu with an RTX 5070 Ti Laptop (sm_120), driver 595.99.02, CARLA 0.9.15, Python 3.10; details are in
`docs/SYSTEM_REPORT.md`.

```bash
# 1. CARLA 0.9.15 + AdditionalMaps in ~/av/carla, Bench2Drive at commit 55831bf in ~/av/Bench2Drive
export CARLA_ROOT=~/av/carla B2D_ROOT=~/av/Bench2Drive
git -C $B2D_ROOT checkout 55831bf && eval/patch_b2d.sh     # 3-line Python 3.10 patch (D-006); scoring untouched

# 2. one conda env for everything (D-001): torch 2.11.0+cu128, TensorRT 11.5.0.63 (pip tensorrt-cu12), carla 0.9.15
conda create -n av python=3.10 && conda activate av
pip install -r docs/env_av_freeze_phase6.txt --extra-index-url https://download.pytorch.org/whl/cu128
pytest -q                                                    # unit tests (math, BEV, planner, safety, TensorRT)

# 3. B3 (oracle stack) on two dev routes; for the full dev set use --set dev --seeds "0 1 2"
eval/run_matrix.sh --name scratch/repro_b3 --config configs/b3.yaml --set ids:26370,10791 --seeds "0"
cat results/scratch/repro_b3/summary.md                      # DS, SR, infractions per km, PRIVILEGED label
```

**Running the benchmark.** `eval/run_matrix.sh` starts a fresh CARLA for every 10 routes, with
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` so it renders on the NVIDIA GPU (D-002). It records a replay
of every route and writes `provenance.txt`. Names starting with `scratch/` are diagnostics: they are never reported and
may be deleted.

**B4/B5 also need the trained models** (D-051, D-052, D-056):
1. Collect data: `scripts/collect_routes.sh` (about 45 GB here).
2. Train: `python -m perception.train --task bev|light ...`.
3. Export the engines: `python -m perception.export_trt`.

The checkpoints go under `results/phase4/` and the engines under `results/phase5/engines/`; both are gitignored.

**Other tools:**
- `scripts/view_replay.sh <run_dir> <route_id> [speed]` replays any recorded route with a chase camera.
- `python -m eval.final_table` rebuilds the results table.

## Demo video

**`docs/media/demo.mp4`** (53 s, 1728×780, 38 MB; kept out of git by `.gitignore`, so publish it separately, e.g. as a release asset). Each clip shows three panels: the chase camera, the
oracle BEV and the learned BEV with candidate trajectories.

1. **Success, route 17749.** A pedestrian steps out; the learned BEV sees them and the car stops, then continues. The
   reported B5 run on this route completed with DS 100.
2. **Failure, route 18490.** The construction props are in the oracle BEV but missing from the learned one, and the car
   hits a traffic-warning sign. Reported DS: 21.5.
3. **Known planner limit, route 26370.** A close-quarters deadlock: the car waits out the time limit. Reported DS:
   40.6.

**How it was made (D-058):** scratch reruns with the final stack's config plus logging switches
(`configs/demo/b5_demo.yaml`, run by `scripts/demo/run_demo.sh`). The camera was rendered offscreen from the reruns' recorder logs
(`scripts/demo/render_camera.sh`, one route per call) and composed by `scripts/demo/make_demo.py`. All three reruns
reproduced the reported outcome. The captions quote the reported runs, not the reruns.

## Documentation

- `docs/DECISIONS.md`: every design decision (D-001 – D-057), with options, why, and an outcome ("was it right?").
- `docs/concepts/`: one note per topic (CARLA basics, BEV, Frenet lattice, TTC safety, pure pursuit/PID, MPC, learned
  BEV, TensorRT, closed-loop evaluation).
- `docs/LEARNING_LOG.md`, `docs/REVIEW_QUESTIONS.md`, `docs/SYSTEM_REPORT.md`.

## License

Our code and documentation are under the MIT License (`LICENSE`). The repo does **not** include CARLA, Bench2Drive,
their assets, collected data, trained checkpoints, TensorRT engines or recorder logs.
- **CARLA** keeps its own license (code MIT; assets CC-BY).
- **Bench2Drive** keeps its own license (CC-BY-NC-ND unless a file says otherwise). It is used unmodified as an external
  tool at commit 55831bf, plus a 3-line local Python 3.10 patch applied on your machine by `eval/patch_b2d.sh` (D-005,
  D-006).

Get both from their official sources.

